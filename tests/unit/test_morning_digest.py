"""Regression checks for the opt-in morning delivery window."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from daily_bot import __main__ as pipeline
from daily_bot import emailer
from daily_bot.models import FAILED_PLACEHOLDER, Subscriber
from daily_bot.summarizer import AsyncGeminiClient


async def test_overnight_scheduled_run_skips_pipeline(test_settings, monkeypatch):
    now = datetime(2026, 12, 14, 5, tzinfo=UTC)
    monkeypatch.setattr(pipeline, "datetime", SimpleNamespace(now=lambda tz: now.astimezone(tz)))
    start = Mock()
    monkeypatch.setattr(pipeline.health, "record_run_start", start)

    await pipeline.run_async(test_settings, morning=True)

    start.assert_not_called()


async def test_prep_cutoff_delivers_saved_stories(test_settings, monkeypatch):
    now = datetime(2026, 12, 14, 13, 26, tzinfo=UTC)
    monkeypatch.setattr(pipeline, "datetime", SimpleNamespace(now=lambda tz: now.astimezone(tz)))
    monkeypatch.setattr(pipeline, "AsyncGeminiClient", Mock())
    monkeypatch.setattr(
        pipeline.health,
        "record_run_start",
        Mock(),
    )
    monkeypatch.setattr(pipeline.health, "reset_stale_run", Mock())
    monkeypatch.setattr(pipeline.health, "record_run_complete", Mock())
    monkeypatch.setattr(pipeline.db, "save_latest_template", Mock())
    monkeypatch.setattr(
        pipeline.db,
        "get_all_subscribers",
        lambda: [Subscriber(email="reader@example.com")],
    )
    article = {
        "title": "BBC news",
        "summary": "Ready to send",
        "url": "https://example.com/story",
        "category": "other",
        "source": "bbc",
    }
    monkeypatch.setattr(
        pipeline.db,
        "get_existing_summaries",
        Mock(
            side_effect=[
                [],
                [
                    article,
                    {**article, "url": "https://example.com/slow", "summary": FAILED_PLACEHOLDER},
                ],
            ]
        ),
    )

    async def slow_collect(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(pipeline, "_collect_sources", slow_collect)
    dispatch = AsyncMock(return_value=(1, 0))
    monkeypatch.setattr(pipeline, "send_daily_digest_async", dispatch)

    await pipeline.run_async(test_settings, morning=True)

    dispatch.assert_awaited_once()
    assert [story.summary for story in dispatch.await_args.args[1]] == ["Ready to send"]
    assert dispatch.await_args.kwargs["deadline"] == now.replace(minute=30)


def test_closed_window_does_not_connect_to_smtp(test_settings, monkeypatch):
    connect = Mock()
    monkeypatch.setattr(emailer.smtplib, "SMTP_SSL", connect)
    past = datetime.now(UTC) - timedelta(seconds=1)

    result = emailer._send_batch_sync(
        test_settings, ["reader@example.com"], "<p>News</p>", "News", past
    )

    assert result == [("reader@example.com", False, "delivery window closed")]
    connect.assert_not_called()


async def test_gemini_request_timeout_advances_model(test_settings):
    test_settings.gemini_models = ["slow", "fast"]
    test_settings.gemini_min_call_interval_seconds = 0
    test_settings.gemini_request_timeout_seconds = 0.01
    client = AsyncGeminiClient(test_settings)
    called = []

    async def generate(model, contents):
        called.append(model)
        if model == "slow":
            await asyncio.Event().wait()
        return SimpleNamespace(text="Ready to send")

    client._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    )
    assert await client.generate("Summarize") == "Ready to send"
    assert called == ["slow", "fast"]
