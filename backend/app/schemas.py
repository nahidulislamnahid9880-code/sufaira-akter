from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class ToolName(str, Enum):
    OPEN_APP = "open_app"
    OPEN_SETTINGS = "open_settings"
    WEB_SEARCH = "web_search"
    OPEN_URL = "open_url"
    DIAL_NUMBER = "dial_number"
    PREPARE_SMS = "prepare_sms"
    SET_ALARM = "set_alarm"
    SET_TIMER = "set_timer"
    CREATE_REMINDER = "create_reminder"
    GET_DATETIME = "get_datetime"
    SCROLL = "scroll"
    ADJUST_DEVICE_SETTING = "adjust_device_setting"
    ASK_CLARIFICATION = "ask_clarification"


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class DeviceContext(BaseModel):
    current_time_iso: str | None = Field(default=None, max_length=64)
    timezone: str | None = Field(default=None, max_length=64)
    locale: str = Field(default="bn-BD", max_length=20)
    installed_app_hints: list[str] = Field(default_factory=list, max_length=40)


class AssistantRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatHistoryItem] = Field(default_factory=list, max_length=20)
    device_context: DeviceContext | None = None
    strict_confirmation: bool = True

    @field_validator("message")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty")
        return cleaned


class AgentStep(BaseModel):
    step_id: str = Field(min_length=1, max_length=40)
    title_bn: str = Field(min_length=1, max_length=200)
    tool_name: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    requires_confirmation: bool = False
    confirmation_prompt_bn: str | None = Field(default=None, max_length=300)


class ProviderStatus(BaseModel):
    provider: Literal["openai", "gemini"]
    role: Literal["primary", "fallback"]
    configured: bool
    healthy: bool
    model: str
    last_error: str | None = None


class AssistantResponse(BaseModel):
    reply_bn: str
    intent_summary_bn: str
    provider_used: Literal["openai", "gemini"]
    fallback_triggered: bool
    needs_clarification: bool = False
    clarification_question_bn: str | None = None
    steps: list[AgentStep] = Field(default_factory=list)
    provider_statuses: list[ProviderStatus] = Field(default_factory=list)
    request_id: str


class StatusResponse(BaseModel):
    status: Literal["ok", "degraded", "unconfigured"]
    service: str
    version: str
    auth_required: bool
    providers: list[ProviderStatus]


class ErrorResponse(BaseModel):
    error_code: str
    detail: str
    detail_bn: str
    provider_statuses: list[ProviderStatus] = Field(default_factory=list)
    request_id: str
