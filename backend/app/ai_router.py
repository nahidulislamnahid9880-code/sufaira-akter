import json
import logging
import re
from typing import Any
import httpx

from app.agent_tools import build_system_prompt, normalize_agent_payload
from app.config import Settings
from app.schemas import AssistantRequest, AssistantResponse, ProviderStatus

logger = logging.getLogger("sufaira.ai_router")


class AllProvidersFailedError(Exception):
    def __init__(self, statuses: list[ProviderStatus]) -> None:
        self.statuses = statuses
        super().__init__("Both primary (OpenAI) and fallback (Gemini) AI providers failed or are unconfigured.")


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON is not an object")
    return parsed


class HybridAIRouter:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._external_client = http_client
        self._last_openai_error: str | None = None
        self._last_gemini_error: str | None = None

    def get_provider_statuses(self) -> list[ProviderStatus]:
        openai_configured = bool(self._settings.openai_api_key.strip())
        gemini_configured = bool(self._settings.gemini_api_key.strip())
        return [
            ProviderStatus(
                provider="openai",
                role="primary",
                configured=openai_configured,
                healthy=openai_configured and self._last_openai_error is None,
                model=self._settings.openai_model,
                last_error=self._last_openai_error,
            ),
            ProviderStatus(
                provider="gemini",
                role="fallback",
                configured=gemini_configured,
                healthy=gemini_configured and self._last_gemini_error is None,
                model=self._settings.gemini_model,
                last_error=self._last_gemini_error,
            ),
        ]

    async def generate(self, req: AssistantRequest, request_id: str) -> AssistantResponse:
        system_prompt = build_system_prompt(req.device_context)

        # 1. Try Primary AI: OpenAI
        openai_error: str | None = None
        if self._settings.openai_api_key.strip():
            try:
                raw_payload = await self._call_openai(system_prompt, req)
                self._last_openai_error = None
                normalized = normalize_agent_payload(raw_payload, req.strict_confirmation)
                return AssistantResponse(
                    reply_bn=normalized["reply_bn"],
                    intent_summary_bn=normalized["intent_summary_bn"],
                    provider_used="openai",
                    fallback_triggered=False,
                    needs_clarification=normalized["needs_clarification"],
                    clarification_question_bn=normalized["clarification_question_bn"],
                    steps=normalized["steps"],
                    provider_statuses=self.get_provider_statuses(),
                    request_id=request_id,
                )
            except Exception as exc:
                openai_error = f"OpenAI unavailable ({type(exc).__name__})"
                self._last_openai_error = openai_error
                logger.warning("[%s] Primary OpenAI failed, triggering Gemini fallback: %s", request_id, openai_error)
        else:
            openai_error = "OpenAI API key is not configured on backend."
            self._last_openai_error = openai_error

        # 2. Try Fallback AI: Google Gemini
        if self._settings.gemini_api_key.strip():
            try:
                raw_payload = await self._call_gemini(system_prompt, req)
                self._last_gemini_error = None
                normalized = normalize_agent_payload(raw_payload, req.strict_confirmation)
                return AssistantResponse(
                    reply_bn=normalized["reply_bn"],
                    intent_summary_bn=normalized["intent_summary_bn"],
                    provider_used="gemini",
                    fallback_triggered=True,
                    needs_clarification=normalized["needs_clarification"],
                    clarification_question_bn=normalized["clarification_question_bn"],
                    steps=normalized["steps"],
                    provider_statuses=self.get_provider_statuses(),
                    request_id=request_id,
                )
            except Exception as exc:
                self._last_gemini_error = f"Gemini unavailable ({type(exc).__name__})"
                logger.error("[%s] Fallback Gemini failed: %s", request_id, self._last_gemini_error)
        else:
            self._last_gemini_error = "Gemini API key is not configured on backend."

        raise AllProvidersFailedError(self.get_provider_statuses())

    async def _get_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._external_client is not None:
            return self._external_client, False
        return httpx.AsyncClient(timeout=self._settings.request_timeout_seconds), True

    async def _call_openai(self, system_prompt: str, req: AssistantRequest) -> dict[str, Any]:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for item in req.history[-12:]:
            messages.append({"role": item.role, "content": item.content})
        messages.append({"role": "user", "content": req.message})

        url = f"{self._settings.openai_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.openai_api_key.strip()}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self._settings.openai_model,
            "messages": messages,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
        }

        client, should_close = await self._get_client()
        try:
            response = await client.post(url, headers=headers, json=body)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            return _extract_json_object(content)
        finally:
            if should_close:
                await client.aclose()

    async def _call_gemini(self, system_prompt: str, req: AssistantRequest) -> dict[str, Any]:
        contents: list[dict[str, Any]] = []
        for item in req.history[-12:]:
            gemini_role = "model" if item.role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": item.content}]})
        contents.append({"role": "user", "parts": [{"text": req.message}]})

        model = self._settings.gemini_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._settings.gemini_api_key.strip(),
        }
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": 0.3,
                "responseMimeType": "application/json",
            },
        }

        client, should_close = await self._get_client()
        try:
            response = await client.post(url, headers=headers, json=body)
            response.raise_for_status()
            data = response.json()
            candidates = data.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts)
            return _extract_json_object(text)
        finally:
            if should_close:
                await client.aclose()
