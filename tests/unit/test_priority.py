"""Unit tests for source priority rules (BBC > G1)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from daily_bot.__main__ import _SOURCE_PRIORITY, _parse_sources, _retry_failed_articles
from daily_bot.circuit_breaker import CircuitBreaker
from daily_bot.config import Settings
from daily_bot.models import FAILED_PLACEHOLDER, ScrapedArticle, Summary


def _settings(sources: str = "bbc,g1") -> Settings:
    return Settings(
        google_api_key="test-key",
        firebase_credentials="{}",
        sender_email="a@b.com",
        sender_password="x" * 16,
        sources=sources,
    )


def test_source_priority_mapping():
    """BBC must have strictly higher priority (lower integer) than G1."""
    assert _SOURCE_PRIORITY["bbc"] < _SOURCE_PRIORITY["g1"]


def test_parse_sources_orders_bbc_before_g1():
    """Even if sources is configured as 'g1, bbc', bbc is sorted first."""
    settings = _settings(sources="g1, bbc")
    assert _parse_sources(settings) == ["bbc", "g1"]


def test_parse_sources_preserves_bbc_first_when_already_first():
    """When configured as 'bbc, g1', bbc remains first."""
    settings = _settings(sources="bbc, g1")
    assert _parse_sources(settings) == ["bbc", "g1"]


def test_parse_sources_places_unknown_sources_after_known_priorities():
    """Unknown/custom sources follow BBC and G1."""
    settings = _settings(sources="custom, g1, bbc, another")
    parsed = _parse_sources(settings)
    assert parsed[:2] == ["bbc", "g1"]
    assert set(parsed[2:]) == {"custom", "another"}


def test_parse_sources_case_insensitive():
    """Priority lookup handles uppercase/mixed-case source names."""
    settings = _settings(sources="G1, BBC")
    assert _parse_sources(settings) == ["BBC", "G1"]


async def test_retry_failed_articles_prioritizes_bbc():
    """During retry pass, failed BBC articles must be retried before failed G1 articles."""
    g1_failed = Summary(
        title="G1 Article",
        summary=FAILED_PLACEHOLDER,
        url="https://g1.globo.com/art1",
        image_url="",
        category="news",
        source="g1",
    )
    bbc_failed = Summary(
        title="BBC Article",
        summary=FAILED_PLACEHOLDER,
        url="https://bbc.com/art2",
        image_url="",
        category="news",
        source="bbc",
    )

    # In existing_summaries, G1 appears first
    existing = [g1_failed, bbc_failed]

    processed_order: list[str] = []

    async def fake_scrape(client, url):
        return ScrapedArticle(
            url=url,
            title="Title",
            content="Content",
            image_url="",
            source="bbc" if "bbc" in url else "g1",
        )

    async def fake_summarize(client, text, title, settings, **kwargs):
        url = kwargs.get("url", "")
        source_name = "bbc" if "bbc" in url else "g1"
        processed_order.append(source_name)
        return Summary(
            title=title,
            summary="Success",
            url=url,
            image_url="",
            category="news",
            source=source_name,
        )

    mock_source_bbc = AsyncMock()
    mock_source_bbc.name = "bbc"
    mock_source_bbc.language = "en"
    mock_source_bbc.scrape_article = fake_scrape

    mock_source_g1 = AsyncMock()
    mock_source_g1.name = "g1"
    mock_source_g1.language = "pt-BR"
    mock_source_g1.scrape_article = fake_scrape

    def mock_resolve(name, settings=None):
        if name == "bbc":
            return mock_source_bbc
        if name == "g1":
            return mock_source_g1
        return None

    settings = _settings()
    breaker = CircuitBreaker(threshold=3, cooldown_seconds=30)
    fake_gemini = AsyncMock()

    with (
        patch("daily_bot.__main__._resolve_source", side_effect=mock_resolve),
        patch("daily_bot.__main__.summarize_article", side_effect=fake_summarize),
        patch("daily_bot.db.save_summaries"),
        patch("daily_bot.db.save_latest_template"),
    ):
        await _retry_failed_articles(
            settings,
            fake_gemini,
            groq_client=None,
            breaker=breaker,
            today_str="2026-09-04",
            existing_summaries=existing,
        )

    # Even though G1 was first in existing_summaries, BBC was retried first!
    assert processed_order == ["bbc", "g1"]
