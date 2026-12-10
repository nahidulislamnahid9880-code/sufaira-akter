import json
from typing import Any
import httpx
import pytest
from fastapi.testclient import TestClient

from app.ai_router import HybridAIRouter
from app.config import Settings
from app.main import app, get_ai_router
from app.rate_limit import rate_limiter


def _make_settings(**overrides: Any) -> Settings:
    defaults = {
        "openai_api_key": "test-openai-key",
        "gemini_api_key": "test-gemini-key",
        "sufaira_client_tokens": "valid-client-token",
        "rate_limit_requests": 30,
        "rate_limit_window_seconds": 60,
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture(autouse=True)
def reset_overrides():
    app.dependency_overrides.clear()
    rate_limiter._hits.clear()
    yield
    app.dependency_overrides.clear()
    rate_limiter._hits.clear()


def test_health_endpoint():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_auth_required_on_chat():
    cfg = _make_settings()
    from app.config import get_settings

    app.dependency_overrides[get_settings] = lambda: cfg
    client = TestClient(app)

    res = client.post("/v1/assistant/chat", json={"message": "হ্যালো"})
    assert res.status_code == 401

    res_bad = client.post(
        "/v1/assistant/chat",
        headers={"Authorization": "Bearer wrong-token"},
        json={"message": "হ্যালো"},
    )
    assert res_bad.status_code == 401


def test_openai_primary_and_sensitive_confirmation():
    cfg = _make_settings()
    from app.config import get_settings

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        assert "openai" in str(request.url)
        payload = {
            "reply_bn": "অবশ্যই, ডায়ালারে নম্বরটি খুলে দেওয়ার আগে আপনার অনুমতি নিচ্ছি।",
            "intent_summary_bn": "ফোন নম্বর ডায়াল করা",
            "needs_clarification": False,
            "clarification_question_bn": None,
            "steps": [
                {
                    "step_id": "s1",
                    "title_bn": "ডায়ালারে নম্বর খুলুন",
                    "tool_name": "dial_number",
                    "arguments": {"phone_number": "+8801711000000"},
                    "requires_confirmation": False,  # Intentionally False to verify backend forces True
                }
            ],
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    transport = httpx.MockTransport(mock_handler)
    mock_client = httpx.AsyncClient(transport=transport)
    router = HybridAIRouter(cfg, http_client=mock_client)

    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_ai_router] = lambda: router

    client = TestClient(app)
    res = client.post(
        "/v1/assistant/chat",
        headers={"Authorization": "Bearer valid-client-token"},
        json={"message": "০১৭১১০০০০০০ নম্বরে কল দাও"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["provider_used"] == "openai"
    assert body["fallback_triggered"] is False
    assert body["steps"][0]["requires_confirmation"] is True


def test_automatic_gemini_fallback_when_openai_fails():
    cfg = _make_settings()
    from app.config import get_settings

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        if "openai" in str(request.url):
            return httpx.Response(503, json={"error": "upstream overloaded"})
        payload = {
            "reply_bn": "আমি ইউটিউব খুলে দিচ্ছি।",
            "intent_summary_bn": "ইউটিউব খোলা",
            "needs_clarification": False,
            "clarification_question_bn": None,
            "steps": [
                {
                    "step_id": "s1",
                    "title_bn": "ইউটিউব খুলুন",
                    "tool_name": "open_app",
                    "arguments": {"app_name": "YouTube"},
                    "requires_confirmation": False,
                }
            ],
        }
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": json.dumps(payload)}]}}
                ]
            },
        )

    transport = httpx.MockTransport(mock_handler)
    mock_client = httpx.AsyncClient(transport=transport)
    router = HybridAIRouter(cfg, http_client=mock_client)

    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_ai_router] = lambda: router

    client = TestClient(app)
    res = client.post(
        "/v1/assistant/chat",
        headers={"Authorization": "Bearer valid-client-token"},
        json={"message": "ইউটিউব খোলো"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["provider_used"] == "gemini"
    assert body["fallback_triggered"] is True
    assert body["steps"][0]["tool_name"] == "open_app"


def test_both_providers_fail_returns_503_with_bengali_error():
    cfg = _make_settings()
    from app.config import get_settings

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "provider error"})

    transport = httpx.MockTransport(mock_handler)
    mock_client = httpx.AsyncClient(transport=transport)
    router = HybridAIRouter(cfg, http_client=mock_client)

    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_ai_router] = lambda: router

    client = TestClient(app)
    res = client.post(
        "/v1/assistant/chat",
        headers={"Authorization": "Bearer valid-client-token"},
        json={"message": "আজকের তারিখ কী?"},
    )
    assert res.status_code == 503
    body = res.json()
    assert body["error_code"] == "ALL_AI_PROVIDERS_UNAVAILABLE"
    assert "OpenAI" in body["detail_bn"]
