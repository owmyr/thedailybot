"""Health check / dead-man's-switch for the daily pipeline.

Writes a `last_run` document to Firestore with status, timing, and counts.
A monitoring system can alert if `last_run.status != "ok"` or if the
document hasn't been updated within a window.
"""

from __future__ import annotations

import logging

from . import db

logger = logging.getLogger(__name__)


def record_run_start(date_str: str) -> None:
    """Mark the start of a run."""
    try:
        from firebase_admin import firestore as _firestore

        db.get_db().collection("health").document("last_run").set(
            {
                "date": date_str,
                "status": "running",
                "started_at": _firestore.SERVER_TIMESTAMP,
            },
            merge=True,
        )
    except Exception:
        logger.exception("Failed to record run start")


def record_run_complete(
    date_str: str,
    scraped: int,
    summarized: int,
    sent: int,
    failed: int,
) -> None:
    """Mark successful completion of a run."""
    try:
        from firebase_admin import firestore as _firestore

        db.get_db().collection("health").document("last_run").set(
            {
                "date": date_str,
                "status": "ok",
                "articles_scraped": scraped,
                "articles_summarized": summarized,
                "emails_sent": sent,
                "emails_failed": failed,
                "completed_at": _firestore.SERVER_TIMESTAMP,
            },
            merge=True,
        )
        logger.info("Health check recorded: ok")
    except Exception:
        logger.exception("Failed to record run completion")


def record_run_failure(date_str: str, error: str) -> None:
    """Mark a run as failed (still useful for monitoring)."""
    try:
        from firebase_admin import firestore as _firestore

        db.get_db().collection("health").document("last_run").set(
            {
                "date": date_str,
                "status": "error",
                "error": error,
                "failed_at": _firestore.SERVER_TIMESTAMP,
            },
            merge=True,
        )
        logger.warning("Health check recorded: error - %s", error)
    except Exception:
        logger.exception("Failed to record run failure")


def reset_stale_run(max_age_seconds: float = 7200.0) -> None:
    """Flip a stuck 'running' doc to 'stale' if older than max_age."""
    try:
        from datetime import UTC, datetime, timedelta

        from firebase_admin import firestore as _firestore

        db_client = db.get_db()
        doc = db_client.collection("health").document("last_run").get()
        if not doc.exists:
            return
        data = doc.to_dict() or {}
        if data.get("status") == "running":
            started = data.get("started_at")
            if started and isinstance(started, datetime):
                if started.tzinfo is None:
                    started = started.replace(tzinfo=UTC)
                if datetime.now(UTC) - started > timedelta(seconds=max_age_seconds):
                    db_client.collection("health").document("last_run").set(
                        {
                            "status": "stale",
                            "stale_at": _firestore.SERVER_TIMESTAMP,
                        },
                        merge=True,
                    )
                    logger.warning("Stale 'running' health doc reset to 'stale'")
    except Exception:
        logger.exception("Failed to reset stale run")
