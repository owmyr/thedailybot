"""Regression tests for health document writes."""

from __future__ import annotations

from unittest.mock import Mock, patch

from daily_bot import health


def _health_db() -> tuple[Mock, Mock]:
    client = Mock()
    document = Mock()
    client.collection.return_value.document.return_value = document
    return client, document


def test_completion_merges_into_existing_health_document():
    client, document = _health_db()

    with patch("daily_bot.health.db.get_db", return_value=client):
        health.record_run_complete("2026-08-19", 1, 1, 1, 0)

    assert document.set.call_args.kwargs["merge"] is True


def test_failure_merges_into_existing_health_document():
    client, document = _health_db()

    with patch("daily_bot.health.db.get_db", return_value=client):
        health.record_run_failure("2026-08-19", "failed")

    assert document.set.call_args.kwargs["merge"] is True


def test_reset_stale_run_flips_old_running():
    from datetime import UTC, datetime, timedelta

    client, document = _health_db()
    stale_doc = Mock(exists=True)
    stale_doc.to_dict.return_value = {
        "status": "running",
        "started_at": datetime.now(UTC) - timedelta(hours=3),
    }
    document.get.return_value = stale_doc

    with patch("daily_bot.health.db.get_db", return_value=client):
        health.reset_stale_run(max_age_seconds=7200)

    document.set.assert_called_once()
    assert document.set.call_args[0][0]["status"] == "stale"
    assert document.set.call_args.kwargs["merge"] is True


def test_reset_stale_run_leaves_recent_running():
    from datetime import UTC, datetime, timedelta

    client, document = _health_db()
    recent_doc = Mock(exists=True)
    recent_doc.to_dict.return_value = {
        "status": "running",
        "started_at": datetime.now(UTC) - timedelta(minutes=10),
    }
    document.get.return_value = recent_doc

    with patch("daily_bot.health.db.get_db", return_value=client):
        health.reset_stale_run(max_age_seconds=7200)

    document.set.assert_not_called()
