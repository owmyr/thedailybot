"""Cloud Run entry points for preparing, sending, and checking the daily digest."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast
from zoneinfo import ZoneInfo

from google.cloud.firestore_v1 import DocumentReference, Transaction, transactional
from pydantic import Field, SecretStr

from . import db
from .__main__ import _collect_sources, _configure_logging, _email_arg, _parse_sources
from .circuit_breaker import CircuitBreaker
from .config import Settings, SmtpSettings
from .delivery import DB_TIMEOUT_SECONDS, DeliveryLedger, DeliveryResult, SmtpSession, recipient_id
from .emailer import render_email_html, render_email_text
from .models import FAILED_PLACEHOLDER, Subscriber, Summary
from .summarizer import AsyncGeminiClient

SAO_PAULO = ZoneInfo("America/Sao_Paulo")
STAGING_COLLECTION = "scheduledSummaries"
logger = logging.getLogger(__name__)


class PrepSettings(Settings):
    """Cloud preparation needs Gemini and Firestore, without SMTP credentials."""

    sender_email: str = ""
    sender_password: SecretStr = SecretStr("")
    firebase_credentials: SecretStr = SecretStr("")
    sources: str = "bbc,g1"
    gemini_busy_retries: int = 2
    gemini_retries: int = 2
    gemini_request_timeout_seconds: float | None = Field(default=90.0, gt=0)


@dataclass(frozen=True)
class Edition:
    send_at: datetime
    test_inbox: str

    @property
    def date(self) -> str:
        return self.send_at.date().isoformat()

    @property
    def key(self) -> str:
        return f"{'shadow' if self.test_inbox else 'live'}-{self.date}"

    @property
    def prep_cutoff(self) -> datetime:
        return self.send_at.replace(hour=9, minute=55)

    @property
    def send_cutoff(self) -> datetime:
        return self.send_at.replace(minute=30)

    @property
    def ref(self) -> DocumentReference:
        return db.get_db().collection("dailyDigestRuns").document(self.key)


def edition_today(test_inbox: str) -> Edition:
    now = datetime.now(SAO_PAULO)
    return Edition(now.replace(hour=10, minute=0, second=0, microsecond=0), test_inbox)


def _usable(article: dict[str, Any]) -> bool:
    summary = article.get("summary")
    return bool(
        article.get("title")
        and isinstance(summary, str)
        and summary.strip()
        and summary.strip() != FAILED_PLACEHOLDER
    )


async def prepare(settings: Settings, edition: Edition) -> None:
    now = datetime.now(SAO_PAULO)
    if not edition.send_at.replace(hour=9, minute=30) <= now < edition.prep_cutoff:
        raise RuntimeError("Preparation is outside the 09:30 to 09:55 window")
    edition.ref.set({"prep_started_at": now}, merge=True, timeout=DB_TIMEOUT_SECONDS)

    def save_article(key: str, article: dict[str, Any]) -> None:
        if datetime.now(SAO_PAULO) < edition.prep_cutoff and _usable(article):
            db.append_summary_transactional(
                key, article, collection=STAGING_COLLECTION, replace_url=True
            )

    breaker = CircuitBreaker(
        threshold=settings.circuit_breaker_threshold,
        cooldown_seconds=settings.circuit_breaker_cooldown_seconds,
    )
    status = "failed"
    try:
        sources = _parse_sources(settings)
        if not sources:
            raise RuntimeError("No sources configured for preparation")
        remaining = (edition.prep_cutoff - datetime.now(SAO_PAULO)).total_seconds()
        async with asyncio.timeout(remaining):
            existing = await asyncio.to_thread(
                db.get_existing_summaries, edition.key, collection=STAGING_COLLECTION
            )
            await _collect_sources(
                settings,
                AsyncGeminiClient(settings),
                breaker,
                edition.key,
                {article["url"] for article in existing if article.get("url") and _usable(article)},
                sources,
                save_article,
            )
        status = "complete"
    except TimeoutError:
        status = "cutoff"
        logger.warning("Preparation reached the 09:55 cutoff for %s", edition.key)
    finally:
        edition.ref.set({"prep_status": status}, merge=True, timeout=DB_TIMEOUT_SECONDS)


def _recipients(edition: Edition) -> dict[str, Subscriber]:
    subscribers = (
        [Subscriber(email=edition.test_inbox, sources=["bbc", "g1"])]
        if edition.test_inbox
        else db.get_all_subscribers()
    )
    return {recipient_id(subscriber.email): subscriber for subscriber in subscribers}


def _freeze_edition(edition: Edition, subscribers: dict[str, Subscriber]) -> dict[str, Any]:
    """Freeze articles and preferences once, including for overlapping send invocations."""
    ref = edition.ref
    articles = [
        article
        for article in db.get_existing_summaries(edition.key, collection=STAGING_COLLECTION)
        if _usable(article)
    ]

    @transactional
    def freeze(transaction: Transaction) -> dict[str, Any]:
        data = ref.get(transaction=transaction, timeout=DB_TIMEOUT_SECONDS).to_dict() or {}
        if "send_started_at" in data:
            return data
        snapshot = {
            "send_started_at": datetime.now(UTC),
            "articles": articles,
            "preferences": {
                key: sorted(set(subscriber.sources)) for key, subscriber in subscribers.items()
            },
        }
        transaction.set(ref, snapshot, merge=True)
        return snapshot

    return cast("dict[str, Any]", freeze(db.get_db().transaction()))


def _record_delivery(
    smtp: SmtpSession,
    ledger: DeliveryLedger,
    email: str,
    bodies: tuple[str, str] | None,
    deadline: datetime,
) -> bool:
    token = ledger.claim(email, deadline)
    if token is None:
        return False

    if bodies is None:
        result = DeliveryResult("skipped", "no_usable_selected_stories")
    else:
        result = smtp.send(email, *bodies, lambda: ledger.before_payload(email, token))
    ledger.finish(email, token, result)
    return result.state == "retryable"


def send(settings: SmtpSettings, edition: Edition, to: str = "") -> None:
    now = datetime.now(SAO_PAULO)
    if not edition.send_at <= now < edition.send_cutoff:
        raise RuntimeError("Delivery is outside the 10:00 to 10:30 window")

    subscribers = _recipients(edition)
    frozen = _freeze_edition(edition, subscribers)
    articles = [Summary(**article) for article in frozen["articles"]]
    preferences = frozen["preferences"]
    targets = [
        key
        for key, subscriber in subscribers.items()
        if key in preferences and (not to or subscriber.email.casefold() == to.casefold())
    ]
    if to and not targets:
        raise ValueError("Requested recipient is unavailable for this edition")

    rendered: dict[tuple[str, ...], tuple[str, str] | None] = {}
    ledger = DeliveryLedger(edition.ref)
    smtp = SmtpSession(settings, edition.send_cutoff)
    configured_names = {"bbc": "BBC News", "g1": "G1"}
    retry_targets: list[str] = []

    def send_to(key: str) -> bool:
        sources = tuple(preferences[key])
        if sources not in rendered:
            selected = [article for article in articles if article.source in sources]
            missing = set(sources) - {article.source for article in selected}
            names = ", ".join(
                configured_names.get(source, source.upper()) for source in sorted(missing)
            )
            note = f"Coverage unavailable at send time: {names}." if names else ""
            rendered[sources] = (
                (
                    render_email_html(selected, coverage_note=note),
                    render_email_text(selected, coverage_note=note),
                )
                if selected
                else None
            )
        return _record_delivery(
            smtp, ledger, subscribers[key].email, rendered[sources], edition.send_cutoff
        )

    try:
        for index, key in enumerate(targets):
            if datetime.now(SAO_PAULO) >= edition.send_cutoff:
                break
            if index and index % settings.email_batch_size == 0:
                smtp.close()
                _wait_before_retry(edition, settings.email_batch_delay_seconds)
            if send_to(key):
                retry_targets.append(key)

        if retry_targets:
            _wait_before_retry(edition, 15)
        for key in retry_targets:
            if datetime.now(SAO_PAULO) >= edition.send_cutoff:
                break
            send_to(key)
    finally:
        smtp.close()

    if articles and not edition.test_inbox and not to:
        db.save_summaries(edition.date, [article.model_dump() for article in articles])
        db.save_latest_template(render_email_html(articles))


def _wait_before_retry(edition: Edition, seconds: float) -> None:
    if (edition.send_cutoff - datetime.now(SAO_PAULO)).total_seconds() > seconds:
        time.sleep(seconds)


def watch(edition: Edition) -> bool:
    if datetime.now(SAO_PAULO) < edition.send_cutoff:
        raise RuntimeError("Watchdog runs at or after 10:30")
    ref = edition.ref
    data = ref.get(timeout=DB_TIMEOUT_SECONDS).to_dict() or {}
    expected = data.get("preferences")
    if expected is None:
        expected = _recipients(edition)
    results = DeliveryLedger(ref).results()
    counts: Counter[str] = Counter()
    accepted_at: list[datetime] = []
    for key in expected:
        result = results.get(key, {})
        state = result.get("state", "pending")
        if state == "in_flight" and result.get("may_have_sent"):
            state = "ambiguous"
        if state == "accepted":
            accepted_at.append(result["accepted_at"])
            if not edition.send_at <= result["accepted_at"] < edition.send_cutoff:
                state = "accepted_late"
        counts[state] += 1

    prep_status = data.get("prep_status", "missing")
    ok = bool(
        data.get("send_started_at")
        and counts["accepted"] == len(expected)
        and prep_status in {"complete", "cutoff"}
    )
    report = {
        "severity": "INFO" if ok else "ERROR",
        "event": "digest_watchdog",
        "edition": edition.key,
        "prep_status": prep_status,
        "send_started": bool(data.get("send_started_at")),
        "last_accepted_at": max(accepted_at).isoformat() if accepted_at else None,
        "ready_sources": sorted({article["source"] for article in data.get("articles", [])}),
        "expected": len(expected),
        "counts": dict(counts),
    }
    print(json.dumps(report), flush=True)
    ref.set({"watchdog": report}, merge=True, timeout=DB_TIMEOUT_SECONDS)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prep", "send", "watchdog"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--test-inbox", type=_email_arg)
    parser.add_argument(
        "--to", type=_email_arg, default="", help="Send only to this live recipient"
    )
    args = parser.parse_args()
    if not args.live and not args.test_inbox:
        parser.error("--test-inbox must contain an email address")
    if args.to and (args.phase != "send" or not args.live):
        parser.error("--to requires send --live")

    _configure_logging("INFO")
    edition = edition_today(args.test_inbox or "")
    logger.info("Starting %s for %s", args.phase, edition.key)
    try:
        if args.phase == "prep":
            # Production prep only requires Gemini and the attached Firestore identity.
            asyncio.run(prepare(PrepSettings(), edition))
        elif args.phase == "send":
            smtp_settings = SmtpSettings()  # type: ignore[call-arg]
            send(smtp_settings, edition, args.to)
        elif not watch(edition):
            raise SystemExit(1)
    except Exception as exc:
        # Validation errors and SMTP responses can contain secret values or addresses.
        print(
            json.dumps(
                {
                    "severity": "ERROR",
                    "event": "digest_phase_error",
                    "phase": args.phase,
                    "edition": edition.key,
                    "error_type": type(exc).__name__,
                }
            ),
            flush=True,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
