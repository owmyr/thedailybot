"""Centralized configuration loaded from environment variables.

Uses Pydantic BaseSettings for validation and type safety.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_GEMINI_MODELS: list[str] = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]


class SmtpSettings(BaseSettings):
    """Settings shared by the legacy pipeline and the scheduled delivery job."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    sender_email: str = Field(..., description="Sender email address")
    sender_password: SecretStr = Field(..., description="Sender email app password")
    smtp_host: str = Field(default="smtp.gmail.com", description="SMTP server host")
    smtp_port: int = Field(default=465, description="SMTP server port")
    email_batch_size: int = Field(default=50, ge=1, description="Subscribers per SMTP batch")
    email_batch_delay_seconds: float = Field(default=2.0, ge=0, description="Delay between batches")
    log_level: str = Field(default="INFO", description="Logging level")


class Settings(SmtpSettings):
    """Application settings loaded from environment variables / .env file."""

    google_api_key: SecretStr = Field(default=SecretStr(""), description="Google Gemini API key")

    gemini_models: list[str] = Field(
        default_factory=lambda: list(DEFAULT_GEMINI_MODELS),
        description="Prioritized list of Gemini models to use in order (quality-first).",
    )
    gemini_busy_retries: int = Field(
        default=6,
        description="Number of retries on 503 (model overloaded/busy) before advancing model.",
    )

    firebase_credentials: SecretStr = Field(
        ...,
        description="Full JSON service account as a string",
    )

    bbc_news_url: str = Field(
        default="https://www.bbc.com/news",
        description="BBC News homepage URL",
    )
    g1_homepage_url: str = Field(
        default="https://g1.globo.com",
        description="G1 homepage URL",
    )
    sources: str = Field(
        default="bbc",
        description="Comma-separated list of news source names to process",
    )
    article_limit: int = Field(default=3, description="Number of articles to process per source")

    gemini_model: str | None = Field(
        default=None,
        description="Optional override for the primary Gemini model name.",
    )
    gemini_retries: int = Field(
        default=6,
        description="Gemini retry attempts for non-quota errors.",
    )
    gemini_request_timeout_seconds: float | None = Field(default=None, gt=0)
    gemini_min_call_interval_seconds: float = Field(
        default=13.0,
        description=(
            "Minimum seconds between Gemini API calls. The free tier is 5 req/min; "
            "spacing calls out by ~13s ensures we never burst the per-minute limit, "
            "which is the most common cause of mid-run 429s."
        ),
    )

    chunk_max_words: int = Field(default=600, description="Max words per chunk")
    summary_min_words: int = Field(default=40, description="Min words to attempt summary")

    scrape_concurrency: int = Field(default=5, description="Max concurrent article scrapes")
    summarize_concurrency: int = Field(
        default=1,
        description="Max concurrent Gemini calls. Keep low (1-2) to stay under the free-tier 5 req/min limit.",
    )
    http_timeout_seconds: float = Field(default=15.0, description="HTTP request timeout")
    http_max_connections: int = Field(default=10, description="Max concurrent HTTP connections")

    circuit_breaker_threshold: int = Field(
        default=3, description="Consecutive failures before short-circuiting"
    )
    circuit_breaker_cooldown_seconds: float = Field(
        default=30.0, description="Cooldown after circuit trips"
    )

    @field_validator("gemini_models", mode="before")
    @classmethod
    def _parse_gemini_models(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            models = [m.strip() for m in v.split(",") if m.strip()]
            return models or list(DEFAULT_GEMINI_MODELS)
        if isinstance(v, list):
            return [str(m).strip() for m in v if str(m).strip()]
        return list(DEFAULT_GEMINI_MODELS)

    @model_validator(mode="after")
    def validate_runtime_settings(self) -> Settings:
        """Reject configurations that cannot run the pipeline safely."""
        if not self.google_api_key.get_secret_value():
            raise ValueError("GOOGLE_API_KEY must be set")
        if self.gemini_model:
            # If a specific gemini_model was requested, ensure it is first in the list
            if self.gemini_model in self.gemini_models:
                self.gemini_models.remove(self.gemini_model)
            self.gemini_models.insert(0, self.gemini_model)
        if not self.gemini_models:
            raise ValueError("gemini_models must not be empty")
        if self.article_limit < 1 or self.article_limit > 100:
            raise ValueError("article_limit must be between 1 and 100")
        if self.gemini_retries < 1 or self.gemini_busy_retries < 1:
            raise ValueError("Gemini retry counts must be at least 1")
        if self.chunk_max_words <= 0 or self.summary_min_words < 0:
            raise ValueError("summary word limits must be non-negative and non-zero")
        if self.chunk_max_words <= self.summary_min_words:
            raise ValueError("chunk_max_words must be greater than summary_min_words")
        if self.email_batch_size < 1:
            raise ValueError("email_batch_size must be at least 1")
        if self.scrape_concurrency < 1 or self.summarize_concurrency < 1:
            raise ValueError("concurrency values must be at least 1")
        if self.http_timeout_seconds <= 0 or self.http_max_connections < 1:
            raise ValueError("HTTP timeout and connection limits must be positive")
        if self.circuit_breaker_threshold < 1 or self.circuit_breaker_cooldown_seconds < 0:
            raise ValueError("circuit breaker values are invalid")
        if self.log_level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("log_level must be a standard logging level")
        return self


def load_settings() -> Settings:
    """Load settings from environment, with clear error on missing required vars."""
    return Settings()  # type: ignore[call-arg]
