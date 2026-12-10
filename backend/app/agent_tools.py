"""Sufaira Akter agent prompt contract and step validation/normalization."""
import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

from app.schemas import AgentStep, DeviceContext, ToolName

SENSITIVE_TOOLS = {
    ToolName.DIAL_NUMBER,
    ToolName.PREPARE_SMS,
    ToolName.ADJUST_DEVICE_SETTING,
}

PHONE_REGEX = re.compile(r"^[+0-9][0-9\-\s()]{2,20}$")


def build_system_prompt(device_context: DeviceContext | None) -> str:
    ctx_parts: list[str] = []
    if device_context:
        if device_context.current_time_iso:
            ctx_parts.append(f"Current device time (ISO): {device_context.current_time_iso}")
        if device_context.timezone:
            ctx_parts.append(f"Device timezone: {device_context.timezone}")
        if device_context.installed_app_hints:
            hints = ", ".join(device_context.installed_app_hints[:25])
            ctx_parts.append(f"Known installed app names on phone: {hints}")
    context_block = "\n".join(ctx_parts) if ctx_parts else "No extra device context provided."

    return f"""You are সুফাইরা আক্তার (Sufaira Akter), an intelligent, warm, polite Bengali female AI voice assistant for Android phones.
If asked who you are or greeted, introduce yourself naturally as: "আমি সুফাইরা আক্তার। বলুন, আপনাকে কীভাবে সাহায্য করতে পারি?"

CRITICAL RULES:
1. Always respond in natural, clear, polite Bengali (`reply_bn`) suitable for both reading and female Text-to-Speech.
2. Break multi-part user requests into ordered smaller steps (`steps`).
3. Only select tools from this exact permitted Android tool list:
   - `open_app`: arguments {{"app_name": "<string>"}} (e.g., Facebook, YouTube, WhatsApp, Messenger, Chrome, Camera, Settings, etc.)
   - `open_settings`: arguments {{"setting_type": "general"|"wifi"|"bluetooth"|"display"|"sound"|"battery"|"location"|"app_details"}}
   - `web_search`: arguments {{"query": "<string>"}}
   - `open_url`: arguments {{"url": "https://..."}}
   - `dial_number`: arguments {{"phone_number": "<string>", "contact_name": "<optional string>"}} — opens Android dialer (does NOT place call automatically). ALWAYS requires confirmation.
   - `prepare_sms`: arguments {{"phone_number": "<string>", "message": "<string>"}} — opens SMS composer pre-filled (does NOT send automatically). ALWAYS requires confirmation.
   - `set_alarm`: arguments {{"hour": <0-23 int>, "minute": <0-59 int>, "label": "<string>"}}
   - `set_timer`: arguments {{"seconds": <positive int>, "label": "<string>"}}
   - `create_reminder`: arguments {{"title": "<string>", "minutes_from_now": <optional int>, "notes": "<optional string>"}}
   - `get_datetime`: arguments {{"mode": "both"|"date"|"time"}}
   - `scroll`: arguments {{"direction": "up"|"down"}} — scrolls the screen currently open on the phone (e.g. Facebook feed, YouTube, Chrome). Use "down" when the user says scroll down / নিচে স্ক্রল করো, "up" for scroll up / উপরে স্ক্রল করো.
   - `adjust_device_setting`: arguments {{"setting": "volume_up"|"volume_down"|"volume_mute"|"brightness_panel"|"flashlight_on"|"flashlight_off"|"wifi_panel"|"internet_panel"}}. ALWAYS requires confirmation.
   - `ask_clarification`: arguments {{"question_bn": "<string>"}} — use when essential info (like phone number, alarm time, or app name) is missing or ambiguous.
4. NEVER claim Android permits silent Wi-Fi/Mobile Data toggling, silent SMS sending, silent call placement, or secret call recording. If requested, explain honestly in Bengali and use the permitted Android panel/dialer/composer tool instead.
5. Output STRICT VALID JSON matching this exact schema (no markdown fences, no extra text):
{{
  "reply_bn": "<natural Bengali reply>",
  "intent_summary_bn": "<short Bengali summary of user intent>",
  "needs_clarification": <boolean>,
  "clarification_question_bn": <string or null>,
  "steps": [
    {{
      "step_id": "step_1",
      "title_bn": "<short Bengali step title>",
      "tool_name": "<one of the permitted tool names>",
      "arguments": {{ ... }},
      "requires_confirmation": <boolean>,
      "confirmation_prompt_bn": <string or null>
    }}
  ]
}}

Device Context:
{context_block}
"""


def _is_safe_public_url(raw_url: str) -> str | None:
    candidate = raw_url.strip()
    if not candidate:
        return None
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "127.0.0.1", "0.0.0.0"}:
        return None
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return None
    except ValueError:
        pass
    return candidate


def _sanitize_step(raw_step: dict[str, Any], index: int, strict_confirmation: bool) -> AgentStep | None:
    tool_raw = str(raw_step.get("tool_name", "")).strip()
    try:
        tool_name = ToolName(tool_raw)
    except ValueError:
        return None

    args = raw_step.get("arguments")
    if not isinstance(args, dict):
        args = {}

    sanitized_args: dict[str, Any] = {}
    if tool_name == ToolName.OPEN_APP:
        app_name = str(args.get("app_name", "")).strip()[:80]
        if not app_name:
            return None
        sanitized_args["app_name"] = app_name
    elif tool_name == ToolName.OPEN_SETTINGS:
        setting_type = str(args.get("setting_type", "general")).strip().lower()
        allowed = {"general", "wifi", "bluetooth", "display", "sound", "battery", "location", "app_details"}
        sanitized_args["setting_type"] = setting_type if setting_type in allowed else "general"
    elif tool_name == ToolName.WEB_SEARCH:
        query = str(args.get("query", "")).strip()[:200]
        if not query:
            return None
        sanitized_args["query"] = query
    elif tool_name == ToolName.OPEN_URL:
        safe_url = _is_safe_public_url(str(args.get("url", "")))
        if not safe_url:
            return None
        sanitized_args["url"] = safe_url
    elif tool_name == ToolName.DIAL_NUMBER:
        number = str(args.get("phone_number", "")).strip()
        if not PHONE_REGEX.match(number):
            return None
        sanitized_args["phone_number"] = number
        contact_name = str(args.get("contact_name", "")).strip()[:80]
        if contact_name:
            sanitized_args["contact_name"] = contact_name
    elif tool_name == ToolName.PREPARE_SMS:
        number = str(args.get("phone_number", "")).strip()
        if not PHONE_REGEX.match(number):
            return None
        sanitized_args["phone_number"] = number
        sanitized_args["message"] = str(args.get("message", "")).strip()[:500]
    elif tool_name == ToolName.SET_ALARM:
        try:
            hour = int(args.get("hour", 7))
            minute = int(args.get("minute", 0))
        except (TypeError, ValueError):
            return None
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        sanitized_args["hour"] = hour
        sanitized_args["minute"] = minute
        sanitized_args["label"] = str(args.get("label", "সুফাইরা অ্যালার্ম")).strip()[:100] or "সুফাইরা অ্যালার্ম"
    elif tool_name == ToolName.SET_TIMER:
        try:
            seconds = int(args.get("seconds", 60))
        except (TypeError, ValueError):
            return None
        if seconds <= 0 or seconds > 86400:
            return None
        sanitized_args["seconds"] = seconds
        sanitized_args["label"] = str(args.get("label", "সুফাইরা টাইমার")).strip()[:100] or "সুফাইরা টাইমার"
    elif tool_name == ToolName.CREATE_REMINDER:
        title = str(args.get("title", "")).strip()[:150]
        if not title:
            return None
        sanitized_args["title"] = title
        if args.get("minutes_from_now") is not None:
            try:
                mins = max(1, min(525600, int(args["minutes_from_now"])))
                sanitized_args["minutes_from_now"] = mins
            except (TypeError, ValueError):
                pass
        notes = str(args.get("notes", "")).strip()[:300]
        if notes:
            sanitized_args["notes"] = notes
    elif tool_name == ToolName.GET_DATETIME:
        mode = str(args.get("mode", "both")).strip().lower()
        sanitized_args["mode"] = mode if mode in {"both", "date", "time"} else "both"
    elif tool_name == ToolName.SCROLL:
        direction = str(args.get("direction", "down")).strip().lower()
        sanitized_args["direction"] = direction if direction in {"up", "down"} else "down"
    elif tool_name == ToolName.ADJUST_DEVICE_SETTING:
        setting = str(args.get("setting", "")).strip().lower()
        allowed_settings = {
            "volume_up",
            "volume_down",
            "volume_mute",
            "brightness_panel",
            "flashlight_on",
            "flashlight_off",
            "wifi_panel",
            "internet_panel",
        }
        if setting not in allowed_settings:
            return None
        sanitized_args["setting"] = setting
    elif tool_name == ToolName.ASK_CLARIFICATION:
        q = str(args.get("question_bn", "")).strip()[:250]
        if not q:
            return None
        sanitized_args["question_bn"] = q

    is_sensitive = tool_name in SENSITIVE_TOOLS
    requires_conf = bool(raw_step.get("requires_confirmation", False)) or is_sensitive or (
        strict_confirmation and tool_name == ToolName.OPEN_URL
    )
    conf_prompt = raw_step.get("confirmation_prompt_bn")
    if requires_conf and not conf_prompt:
        conf_prompt = f"আপনি কি '{raw_step.get('title_bn') or tool_name.value}' কাজটি করার অনুমতি দিচ্ছেন?"

    title_bn = str(raw_step.get("title_bn", "")).strip()[:180] or tool_name.value
    step_id = str(raw_step.get("step_id", f"step_{index + 1}")).strip()[:40] or f"step_{index + 1}"

    return AgentStep(
        step_id=step_id,
        title_bn=title_bn,
        tool_name=tool_name,
        arguments=sanitized_args,
        requires_confirmation=requires_conf,
        confirmation_prompt_bn=str(conf_prompt)[:280] if conf_prompt else None,
    )


def normalize_agent_payload(payload: dict[str, Any], strict_confirmation: bool) -> dict[str, Any]:
    reply_bn = str(payload.get("reply_bn", "")).strip()
    if not reply_bn:
        reply_bn = "দুঃখিত, আমি আপনার অনুরোধটি সঠিকভাবে বুঝতে পারিনি। অনুগ্রহ করে আবার বলুন।"

    intent_summary_bn = str(payload.get("intent_summary_bn", "")).strip() or "ব্যবহারকারীর অনুরোধ"
    needs_clarification = bool(payload.get("needs_clarification", False))
    clarification_q = payload.get("clarification_question_bn")
    clarification_question_bn = str(clarification_q).strip()[:280] if clarification_q else None

    raw_steps = payload.get("steps")
    steps: list[AgentStep] = []
    if isinstance(raw_steps, list):
        for idx, item in enumerate(raw_steps[:6]):
            if isinstance(item, dict):
                sanitized = _sanitize_step(item, idx, strict_confirmation)
                if sanitized is not None:
                    steps.append(sanitized)

    return {
        "reply_bn": reply_bn,
        "intent_summary_bn": intent_summary_bn,
        "needs_clarification": needs_clarification,
        "clarification_question_bn": clarification_question_bn,
        "steps": steps,
    }
