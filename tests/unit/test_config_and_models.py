"""Unit tests for the Pydantic config and data models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from daily_bot.config import Settings, load_settings
from daily_bot.models import VALID_CATEGORIES, ScrapedArticle, Subscriber, Summary


def test_settings_require_google_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path):
    # The pipeline requires GOOGLE_API_KEY for Gemini.
    for var in (
        "GOOGLE_API_KEY",
        "FIREBASE_CREDENTIALS",
        "SENDER_EMAIL",
        "SENDER_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)

    class NoEnvSettings(Settings):
        model_config = {"env_file": None, "extra": "ignore"}

    with pytest.raises(ValidationError, match="GOOGLE_API_KEY must be set"):
        NoEnvSettings(  # type: ignore[call-arg]
            firebase_credentials="{}",
            sender_email="a@b.c",
            sender_password="password",
        )


def test_settings_gemini_models_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path):
    for var in ("GOOGLE_API_KEY",):
        monkeypatch.delenv(var, raising=False)

    class NoEnvSettings(Settings):
        model_config = {"env_file": None, "extra": "ignore"}

    settings = NoEnvSettings(  # type: ignore[call-arg]
        google_api_key="test-key",
        firebase_credentials="{}",
        sender_email="a@b.c",
        sender_password="password",
    )
    assert settings.gemini_models == [
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    assert settings.gemini_busy_retries == 6


def test_settings_gemini_models_string_parsing():
    settings = Settings(
        google_api_key="test-key",
        firebase_credentials="{}",
        sender_email="a@b.c",
        sender_password="password",
        gemini_models="gemini-3.8-flash, gemini-3.7-flash",  # type: ignore[arg-type]
    )
    assert settings.gemini_models == ["gemini-3.8-flash", "gemini-3.7-flash"]


def test_settings_require_firebase_credentials(monkeypatch: pytest.MonkeyPatch):
    for var in ("GOOGLE_API_KEY", "FIREBASE_CREDENTIALS", "SENDER_EMAIL", "SENDER_PASSWORD"):
        monkeypatch.delenv(var, raising=False)

    class NoEnvSettings(Settings):
        model_config = {"env_file": None, "extra": "ignore"}

    with pytest.raises(ValidationError):
        NoEnvSettings(  # type: ignore[call-arg]
            google_api_key="k",
            sender_email="a@b.c",
            sender_password="password",
        )


def test_settings_require_sender_email(monkeypatch: pytest.MonkeyPatch):
    for var in ("GOOGLE_API_KEY", "FIREBASE_CREDENTIALS", "SENDER_EMAIL", "SENDER_PASSWORD"):
        monkeypatch.delenv(var, raising=False)

    class NoEnvSettings(Settings):
        model_config = {"env_file": None, "extra": "ignore"}

    with pytest.raises(ValidationError):
        NoEnvSettings(  # type: ignore[call-arg]
            google_api_key="k",
            firebase_credentials="{}",
            sender_password="password",
        )


def test_settings_require_sender_password(monkeypatch: pytest.MonkeyPatch):
    for var in ("GOOGLE_API_KEY", "FIREBASE_CREDENTIALS", "SENDER_EMAIL", "SENDER_PASSWORD"):
        monkeypatch.delenv(var, raising=False)

    class NoEnvSettings(Settings):
        model_config = {"env_file": None, "extra": "ignore"}

    with pytest.raises(ValidationError):
        NoEnvSettings(  # type: ignore[call-arg]
            google_api_key="k",
            firebase_credentials="{}",
            sender_email="a@b.c",
        )


def test_settings_defaults(test_settings: Settings):
    """Defaults should be sensible for production use."""
    assert test_settings.smtp_host == "smtp.gmail.com"
    assert test_settings.smtp_port == 465
    assert test_settings.bbc_news_url == "https://www.bbc.com/news"
    assert test_settings.gemini_models == [
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    assert test_settings.gemini_busy_retries == 6
    assert test_settings.gemini_retries == 6
    assert test_settings.scrape_concurrency == 5
    assert test_settings.summarize_concurrency == 1
    assert test_settings.circuit_breaker_threshold == 3
    assert test_settings.email_batch_size == 50
    assert test_settings.log_level == "INFO"


def test_settings_override_from_env(monkeypatch: pytest.MonkeyPatch):
    """Environment variables should override defaults."""
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    monkeypatch.setenv("FIREBASE_CREDENTIALS", "{}")
    monkeypatch.setenv("SENDER_EMAIL", "env@example.com")
    monkeypatch.setenv("SENDER_PASSWORD", "envpass")
    monkeypatch.setenv("ARTICLE_LIMIT", "20")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    s = load_settings()
    assert s.google_api_key.get_secret_value() == "env-key"
    assert s.article_limit == 20
    assert s.log_level == "DEBUG"


def test_settings_repr_redacts_secrets(test_settings: Settings):
    rendered = repr(test_settings)
    assert "password1234" not in rendered
    assert "service_account" not in rendered


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("article_limit", 0),
        ("email_batch_size", 0),
        ("scrape_concurrency", 0),
        ("summarize_concurrency", 0),
        ("http_timeout_seconds", 0),
        ("http_max_connections", 0),
        ("chunk_max_words", 40),
        ("log_level", "VERBOSE"),
    ],
)
def test_settings_reject_invalid_runtime_values(test_settings: Settings, field: str, value):
    data = test_settings.model_dump()
    data[field] = value
    with pytest.raises(ValidationError):
        type(test_settings)(**data)


def test_summary_model_validates():
    s = Summary(
        title="T",
        summary="S",
        category="world",
        url="https://x.com",
        image_url="",
    )
    assert s.title == "T"
    assert s.image_url == ""


def test_scraped_article_optional_image():
    a = ScrapedArticle(
        url="https://x.com",
        title="T",
        content="C",
    )
    assert a.image_url is None


def test_valid_categories_completeness():
    """Make sure the allowlist has all 9 expected values."""
    expected = {
        "politics",
        "world",
        "business",
        "tech",
        "science",
        "health",
        "uk",
        "europe",
        "other",
    }
    assert expected == VALID_CATEGORIES


def test_subscriber_defaults_to_bbc():
    """A subscriber without explicit sources should default to ['bbc']."""
    sub = Subscriber(email="user@example.com")
    assert sub.email == "user@example.com"
    assert sub.sources == ["bbc"]
    assert sub.subscribed_at is None


def test_subscriber_accepts_custom_sources():
    """A subscriber may specify any list of source names."""
    sub = Subscriber(email="user@example.com", sources=["bbc", "g1"])
    assert sub.sources == ["bbc", "g1"]


def test_subscriber_empty_sources_allowed():
    """An empty source list is a valid (if unusual) configuration."""
    sub = Subscriber(email="user@example.com", sources=[])
    assert sub.sources == []


def test_subscriber_default_factory_is_independent():
    """Each subscriber's default sources list should be a fresh instance."""
    a = Subscriber(email="a@x.com")
    b = Subscriber(email="b@x.com")
    a.sources.append("g1")
    assert b.sources == ["bbc"]


def test_subscriber_geo_fields_default_to_none():
    """Legacy subscribers have no geo data; all geo fields should be None by default."""
    sub = Subscriber(email="user@example.com")
    assert sub.country is None
    assert sub.city is None
    assert sub.timezone is None
    assert sub.browser_timezone is None
    assert sub.lat is None
    assert sub.lon is None


def test_subscriber_accepts_geo_fields():
    """A subscriber record can carry IP and browser geolocation data."""
    sub = Subscriber(
        email="user@example.com",
        country="Brazil",
        city="Sao Paulo",
        timezone="America/Sao_Paulo",
        browser_timezone="America/Sao_Paulo",
        lat=-23.55,
        lon=-46.63,
    )
    assert sub.country == "Brazil"
    assert sub.city == "Sao Paulo"
    assert sub.timezone == "America/Sao_Paulo"
    assert sub.browser_timezone == "America/Sao_Paulo"
    assert sub.lat == -23.55
    assert sub.lon == -46.63


def test_parse_args_defaults():
    """Default arguments when running without CLI flags."""
    from daily_bot.__main__ import _parse_args

    args = _parse_args([])
    assert args == {"retry_failed_only": False, "dry_run": False, "to": "", "morning": False}


def test_parse_args_flags():
    """Parsing individual flags."""
    from daily_bot.__main__ import _parse_args

    assert _parse_args(["--dry-run"])["dry_run"] is True
    assert _parse_args(["--retry-failed"])["retry_failed_only"] is True
    assert _parse_args(["--to", "alice@example.com"])["to"] == "alice@example.com"
    assert _parse_args(["--morning"])["morning"] is True


def test_parse_args_invalid_to():
    """Invalid email passed to --to exits with code 2."""
    from daily_bot.__main__ import _parse_args

    with pytest.raises(SystemExit):
        _parse_args(["--to", "not-an-email"])
