from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Sufaira Akter Hybrid AI Backend"
    app_version: str = "1.0.0"

    # Primary AI: OpenAI
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")

    # Fallback AI: Google Gemini
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")

    # Client Bearer tokens (comma-separated)
    sufaira_client_tokens: str = Field(default="", alias="SUFAIRA_CLIENT_TOKENS")

    # Security & runtime
    allowed_origins: str = Field(default="https://localhost", alias="ALLOWED_ORIGINS")
    rate_limit_requests: int = Field(default=30, ge=1, le=1000, alias="RATE_LIMIT_REQUESTS")
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600, alias="RATE_LIMIT_WINDOW_SECONDS")
    request_timeout_seconds: float = Field(default=25.0, ge=3.0, le=120.0, alias="REQUEST_TIMEOUT_SECONDS")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    def parsed_client_tokens(self) -> list[str]:
        return [token.strip() for token in self.sufaira_client_tokens.split(",") if token.strip()]

    def parsed_allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
