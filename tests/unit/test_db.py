"""Regression tests for Firestore client lifecycle helpers."""

from __future__ import annotations

from unittest.mock import patch

from daily_bot import db


def test_reset_db_is_safe_without_initialized_firebase_app():
    with (
        patch("firebase_admin.get_app", side_effect=ValueError),
        patch("firebase_admin.delete_app") as delete_app,
    ):
        db.reset_db()

    delete_app.assert_not_called()


def test_get_all_subscribers_reads_camel_case_subscribed_at():
    from datetime import UTC, datetime
    from unittest.mock import Mock

    now = datetime.now(UTC)
    doc_mock = Mock()
    doc_mock.to_dict.return_value = {
        "email": "user@example.com",
        "sources": ["bbc", "g1"],
        "subscribedAt": now,
    }
    client_mock = Mock()
    client_mock.collection.return_value.stream.return_value = [doc_mock]

    with patch("daily_bot.db.get_db", return_value=client_mock):
        subscribers = db.get_all_subscribers()

    assert len(subscribers) == 1
    assert subscribers[0].email == "user@example.com"
    assert subscribers[0].subscribed_at == now
