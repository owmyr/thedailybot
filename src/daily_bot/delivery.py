"""Transactional recipient claims and SMTP handoff for scheduled digests."""

from __future__ import annotations

import hashlib
import re
import smtplib
import ssl
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.policy import SMTP
from typing import Any, cast
from uuid import uuid4

from google.cloud.firestore_v1 import DocumentReference, Transaction, transactional

from . import db
from .config import SmtpSettings
from .emailer import _build_message

LEASE_LENGTH = timedelta(minutes=2)
SOCKET_TIMEOUT_SECONDS = 20.0
DB_TIMEOUT_SECONDS = 5.0


def recipient_id(email: str) -> str:
    return hashlib.sha256(email.casefold().encode()).hexdigest()


class DeliveryLedger:
    """Serialize a recipient's attempts and keep uncertain sends out of retries."""

    def __init__(self, edition: DocumentReference) -> None:
        self._recipients = edition.collection("recipients")

    def _update(
        self,
        email: str,
        change: Callable[[dict[str, Any]], dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        ref = self._recipients.document(recipient_id(email))

        @transactional
        def update(transaction: Transaction) -> dict[str, Any] | None:
            data = ref.get(transaction=transaction, timeout=DB_TIMEOUT_SECONDS).to_dict() or {}
            updates = change(data)
            if updates is not None:
                transaction.set(ref, updates, merge=True)
            return updates

        return cast("dict[str, Any] | None", update(db.get_db().transaction()))

    def claim(self, email: str, deadline: datetime) -> str | None:
        token = uuid4().hex

        def claim_if_available(data: dict[str, Any]) -> dict[str, Any] | None:
            now = datetime.now(UTC)
            state = data.get("state", "pending")
            if now >= deadline:
                return None
            if state == "in_flight":
                if data["lease_until"] > now:
                    return None
                if data.get("may_have_sent"):
                    return {"state": "ambiguous", "reason": "worker_lost_during_smtp"}
            elif state not in {"pending", "retryable"}:
                return None

            return {
                "state": "in_flight",
                "token": token,
                "claimed_at": now,
                "lease_until": min(deadline, now + LEASE_LENGTH),
                "may_have_sent": False,
                "reason": None,
            }

        updates = self._update(email, claim_if_available)
        return token if updates is not None and updates.get("token") == token else None

    def before_payload(self, email: str, token: str) -> bool:
        def arm(data: dict[str, Any]) -> dict[str, Any] | None:
            if (
                data.get("state") == "in_flight"
                and data.get("token") == token
                and data["lease_until"] > datetime.now(UTC)
            ):
                return {"may_have_sent": True}
            return None

        return self._update(email, arm) is not None

    def finish(self, email: str, token: str, result: DeliveryResult) -> None:
        def finish_owned(data: dict[str, Any]) -> dict[str, Any] | None:
            if data.get("token") == token and (
                data.get("state") == "in_flight" or data.get("reason") == "worker_lost_during_smtp"
            ):
                return {
                    "state": result.state,
                    "reason": result.reason,
                    "accepted_at": result.accepted_at,
                }
            return None

        self._update(email, finish_owned)

    def results(self) -> dict[str, dict[str, Any]]:
        return {
            snapshot.id: snapshot.to_dict() or {}
            for snapshot in self._recipients.stream(timeout=DB_TIMEOUT_SECONDS)
        }


@dataclass(frozen=True)
class DeliveryResult:
    state: str
    reason: str
    accepted_at: datetime | None = None


def _rejected(code: int) -> DeliveryResult:
    return DeliveryResult("retryable" if 400 <= code < 500 else "permanent", f"smtp_{code}")


class SmtpSession:
    """Reuse a connection and expose the boundary where Gmail may accept a message."""

    def __init__(self, settings: SmtpSettings, deadline: datetime) -> None:
        self.settings = settings
        self.deadline = deadline
        self.server: smtplib.SMTP_SSL | None = None

    def close(self) -> None:
        if self.server is not None:
            self.server.close()
            self.server = None

    def _timeout(self) -> float:
        remaining = (self.deadline - datetime.now(UTC)).total_seconds()
        if remaining <= 0:
            raise TimeoutError("Delivery window closed")
        return min(remaining, SOCKET_TIMEOUT_SECONDS)

    def _bound_socket(self, server: smtplib.SMTP_SSL) -> None:
        if server.sock is None:
            raise smtplib.SMTPServerDisconnected("SMTP connection closed")
        server.sock.settimeout(self._timeout())

    def send(
        self,
        email: str,
        html: str,
        text: str,
        before_payload: Callable[[], bool],
    ) -> DeliveryResult:
        # MIME encodes non-ASCII text. SMTP policy supplies CRLF and we dot-stuff the body.
        message = _build_message(self.settings, email, html, text).as_bytes(policy=SMTP)
        payload = re.sub(rb"(?m)^\.", b"..", message)
        if not payload.endswith(b"\r\n"):
            payload += b"\r\n"
        payload += b".\r\n"
        payload_started = False
        try:
            if self.server is None:
                self.server = smtplib.SMTP_SSL(
                    self.settings.smtp_host,
                    self.settings.smtp_port,
                    timeout=self._timeout(),
                    context=ssl.create_default_context(),
                )
                self._bound_socket(self.server)
                self.server.login(
                    self.settings.sender_email, self.settings.sender_password.get_secret_value()
                )
            server = self.server
            commands: tuple[tuple[tuple[int, ...], Callable[[], tuple[int, bytes]]], ...] = (
                ((250,), lambda: server.mail(self.settings.sender_email)),
                ((250, 251, 252), lambda: server.rcpt(email)),
                ((354,), lambda: server.docmd("DATA")),
            )
            for expected, command in commands:
                self._bound_socket(server)
                code, _ = command()
                if code not in expected:
                    self.close()
                    return _rejected(code)

            if not before_payload():
                self.close()
                return DeliveryResult("retryable", "claim_expired")
            self._bound_socket(server)
            payload_started = True
            server.send(payload)
            self._bound_socket(server)
            code, _ = server.getreply()
            if code == 250:
                return DeliveryResult("accepted", "smtp_250", datetime.now(UTC))
            self.close()
            return (
                _rejected(code)
                if 400 <= code < 600
                else DeliveryResult("ambiguous", "unexpected_data_reply")
            )
        except smtplib.SMTPResponseException as exc:
            self.close()
            if payload_started and not 400 <= exc.smtp_code < 600:
                return DeliveryResult("ambiguous", "unexpected_data_reply")
            return _rejected(exc.smtp_code)
        except (OSError, smtplib.SMTPException):
            self.close()
            if payload_started:
                return DeliveryResult("ambiguous", "data_reply_lost")
            return DeliveryResult("retryable", "smtp_connection_failed")
