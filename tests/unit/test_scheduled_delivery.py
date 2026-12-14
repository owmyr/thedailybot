"""Exercise the delivery deadline and failure boundaries without live services."""

from __future__ import annotations

import asyncio
import smtplib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from daily_bot import delivery, scheduled
from daily_bot.models import FAILED_PLACEHOLDER
from daily_bot.summarizer import AsyncGeminiClient

EMAIL = "reader@example.com"


@pytest.fixture
def ledger(monkeypatch):
    records = {}
    lock = Lock()

    def document(key):
        return SimpleNamespace(
            key=key,
            get=lambda **_: SimpleNamespace(to_dict=lambda: records.get(key, {}).copy()),
        )

    recipients = SimpleNamespace(document=document)
    edition = SimpleNamespace(collection=lambda _: recipients)
    transaction = SimpleNamespace(
        set=lambda ref, data, **_: records.setdefault(ref.key, {}).update(data)
    )
    monkeypatch.setattr(
        delivery.db, "get_db", lambda: SimpleNamespace(transaction=lambda: transaction)
    )

    def transactional(fn):
        def update(current_transaction):
            with lock:
                return fn(current_transaction)

        return update

    monkeypatch.setattr(delivery, "transactional", transactional)
    return delivery.DeliveryLedger(edition), records


def test_concurrent_claims_and_acceptance_are_terminal(ledger):
    store, records = ledger
    deadline = datetime.now(UTC) + timedelta(minutes=10)
    with ThreadPoolExecutor() as pool:
        claims = list(pool.map(lambda email: store.claim(email, deadline), [EMAIL, EMAIL.upper()]))
    tokens = [token for token in claims if token]
    assert len(tokens) == 1

    assert store.before_payload(EMAIL, tokens[0])
    store.finish(
        EMAIL, tokens[0], delivery.DeliveryResult("accepted", "smtp_250", datetime.now(UTC))
    )
    assert store.claim(EMAIL, deadline) is None
    assert records[delivery.recipient_id(EMAIL)]["state"] == "accepted"


@pytest.mark.parametrize("payload_may_have_sent", [True, False])
def test_expired_lease_only_retries_if_payload_could_not_have_sent(ledger, payload_may_have_sent):
    store, records = ledger
    deadline = datetime.now(UTC) + timedelta(minutes=10)
    first_token = store.claim(EMAIL, deadline)
    if payload_may_have_sent:
        assert store.before_payload(EMAIL, first_token)
    state = records[delivery.recipient_id(EMAIL)]
    state["lease_until"] = datetime.now(UTC) - timedelta(seconds=1)

    second_token = store.claim(EMAIL, deadline)
    if payload_may_have_sent:
        assert second_token is None
        assert state["state"] == "ambiguous"
        assert store.claim(EMAIL, deadline) is None
    else:
        assert second_token != first_token
        assert not store.before_payload(EMAIL, first_token)
        assert store.before_payload(EMAIL, second_token)


@pytest.fixture
def smtp(test_settings, monkeypatch):
    server = Mock()
    server.mail.return_value = (250, b"OK")
    server.rcpt.return_value = (250, b"OK")
    server.docmd.return_value = (354, b"Send data")
    server.getreply.return_value = (250, b"Accepted")
    connector = Mock(return_value=server)
    monkeypatch.setattr(delivery.smtplib, "SMTP_SSL", connector)
    session = delivery.SmtpSession(test_settings, datetime.now(UTC) + timedelta(minutes=1))
    return session, server, connector


def test_smtp_reuses_connection_and_records_acceptance(smtp):
    session, server, connector = smtp
    for email in (EMAIL, "another@example.com"):
        result = session.send(email, "<p>Digest</p>", "Digest", lambda: True)
        assert result.state == "accepted"
        assert result.accepted_at is not None
    connector.assert_called_once()
    server.login.assert_called_once()
    assert server.send.call_count == 2
    assert server.send.call_args.args[0].endswith(b"\r\n.\r\n")


@pytest.mark.parametrize(
    ("command", "state"),
    [("rcpt", "retryable"), ("send", "ambiguous"), ("getreply", "ambiguous")],
)
def test_smtp_disconnect_classification(smtp, command, state):
    session, server, _ = smtp
    getattr(server, command).side_effect = smtplib.SMTPServerDisconnected()
    arm = Mock(return_value=True)
    assert session.send(EMAIL, "<p>Digest</p>", "Digest", arm).state == state
    assert arm.called == (command != "rcpt")


@pytest.mark.parametrize(("code", "state"), [(451, "retryable"), (550, "permanent")])
def test_final_smtp_rejection_is_confirmed(smtp, code, state):
    session, server, _ = smtp
    server.getreply.return_value = (code, b"Rejected")
    assert session.send(EMAIL, "<p>Digest</p>", "Digest", lambda: True).state == state


def test_stale_worker_cannot_transmit_payload(smtp):
    session, server, _ = smtp
    assert session.send(EMAIL, "<p>Digest</p>", "Digest", lambda: False).state == "retryable"
    server.send.assert_not_called()


async def test_gemini_request_timeout_advances_model(test_settings):
    test_settings.gemini_models = ["slow", "fast"]
    test_settings.gemini_min_call_interval_seconds = 0.0
    test_settings.gemini_request_timeout_seconds = 0.01
    client = AsyncGeminiClient(test_settings)
    calls = []

    async def generate(model, contents):
        calls.append(model)
        if model == "slow":
            await asyncio.Event().wait()
        return SimpleNamespace(text="Ready")

    client._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    )
    assert await client.generate("Summarize") == "Ready"
    assert calls == ["slow", "fast"]


async def test_prep_deadline_preserves_finished_shadow_stories(test_settings, monkeypatch):
    send_time = datetime(2026, 12, 9, 10, tzinfo=scheduled.SAO_PAULO)
    now = send_time.replace(hour=9, minute=54, second=59, microsecond=900000)
    monkeypatch.setattr(scheduled, "datetime", SimpleNamespace(now=lambda tz: now.astimezone(tz)))
    status = Mock()
    monkeypatch.setattr(scheduled.Edition, "ref", property(lambda _: SimpleNamespace(set=status)))
    monkeypatch.setattr(scheduled.db, "get_existing_summaries", lambda *a, **k: [])
    save = Mock()
    monkeypatch.setattr(scheduled.db, "append_summary_transactional", save)
    monkeypatch.setattr(scheduled, "AsyncGeminiClient", Mock())

    async def collect(settings, gemini, breaker, key, existing, sources, persist):
        persist(key, {"title": "Finished", "summary": "A ready summary"})
        persist(key, {"title": "Failed", "summary": FAILED_PLACEHOLDER})
        await asyncio.Event().wait()

    monkeypatch.setattr(scheduled, "_collect_sources", collect)
    await scheduled.prepare(test_settings, scheduled.Edition(send_time, EMAIL))
    save.assert_called_once()
    assert save.call_args.args[0] == "shadow-2026-12-09"
    assert status.call_args.args[0] == {"prep_status": "cutoff"}


def test_watchdog_reports_late_and_uncertain_deliveries(monkeypatch, capsys):
    send_time = datetime(2026, 12, 9, 10, tzinfo=scheduled.SAO_PAULO)
    edition = scheduled.Edition(send_time, "")
    monkeypatch.setattr(
        scheduled, "datetime", SimpleNamespace(now=lambda tz: edition.send_cutoff.astimezone(tz))
    )
    data = {
        "send_started_at": send_time,
        "prep_status": "complete",
        "preferences": {"a": ["bbc"], "b": ["g1"], "c": ["bbc"]},
    }
    ref = Mock()
    ref.get.return_value.to_dict.return_value = data
    monkeypatch.setattr(scheduled.Edition, "ref", property(lambda _: ref))
    store = Mock()
    store.results.return_value = {
        "a": {"state": "accepted", "accepted_at": edition.send_cutoff + timedelta(seconds=1)},
        "b": {"state": "in_flight", "may_have_sent": True},
    }
    monkeypatch.setattr(scheduled, "DeliveryLedger", lambda _: store)

    assert not scheduled.watch(edition)
    assert '"event": "digest_watchdog"' in capsys.readouterr().out
    assert ref.set.call_args.args[0]["watchdog"]["counts"] == {
        "accepted_late": 1,
        "ambiguous": 1,
        "pending": 1,
    }


def test_send_routes_partial_coverage_and_skips_empty_preferences(test_settings, monkeypatch):
    from daily_bot.models import Subscriber

    send_time = datetime(2026, 12, 9, 10, tzinfo=scheduled.SAO_PAULO)
    edition = scheduled.Edition(send_time, "")
    monkeypatch.setattr(
        scheduled, "datetime", SimpleNamespace(now=lambda tz: send_time.astimezone(tz))
    )
    monkeypatch.setattr(scheduled.Edition, "ref", property(lambda _: Mock()))
    members = {
        "both": Subscriber(email=EMAIL, sources=["bbc", "g1"]),
        "g1": Subscriber(email="g1@example.com", sources=["g1"]),
    }
    monkeypatch.setattr(scheduled, "_recipients", lambda _: members)
    monkeypatch.setattr(
        scheduled,
        "_freeze_edition",
        lambda *_: {
            "articles": [
                {"title": "BBC headline", "summary": "Ready", "source": "bbc", "category": "world"}
            ],
            "preferences": {"both": ["bbc", "g1"], "g1": ["g1"]},
        },
    )
    record = Mock(return_value=False)
    monkeypatch.setattr(scheduled, "_record_delivery", record)
    monkeypatch.setattr(scheduled.db, "save_summaries", Mock())
    monkeypatch.setattr(scheduled.db, "save_latest_template", Mock())
    scheduled.send(test_settings, edition)

    both, g1 = [call.args for call in record.call_args_list]
    assert both[2] == EMAIL
    assert all("Coverage unavailable at send time: G1." in body for body in both[3])
    assert g1[2] == "g1@example.com"
    assert g1[3] is None
