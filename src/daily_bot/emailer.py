"""Email rendering and dispatch.

Refactored from email_sender.py with:
- Jinja2 template (no inline HTML string)
- html.escape() on all dynamic content (XSS fix)
- Settings injection (no more positional arg sprawl)
- Per-subscriber sending (BCC-free, individual delivery)
- Batch + delay logic to respect SMTP rate limits
- Per-subscriber result callback for audit logging
- Async dispatch via asyncio.to_thread for non-blocking sends
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import smtplib
import ssl
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from functools import partial
from pathlib import Path
from urllib.parse import quote

import jinja2

from .config import Settings
from .models import Summary

logger = logging.getLogger(__name__)

ResultCallback = Callable[
    [str, str, str | None],
    Awaitable[None] | None,
]

TEMPLATE_DIR = Path(__file__).parent / "templates"

THEME = {
    "bg_color": "#faf9f6",
    "card_bg": "#ffffff",
    "primary": "#709775",
    "primary_dark": "#4a6b4e",
    "text_dark": "#292524",
    "text_light": "#78716c",
    "accent": "#e5989b",
}

_jinja_env = jinja2.Environment(
    autoescape=True,
    loader=jinja2.FileSystemLoader(str(TEMPLATE_DIR)),
)


def _branded_placeholder(text: str) -> str:
    safe_text = quote(text)
    return f"https://placehold.co/600x300/F0F4F1/709775?text={safe_text}"


def _safe_http_url(url: str) -> str:
    """Allow only web URLs in links and image sources."""
    return url if url.lower().startswith(("http://", "https://")) else ""


def _prepare_article(article: Summary) -> dict[str, str]:
    raw_img = _safe_http_url(article.image_url)
    image_src = raw_img if raw_img else _branded_placeholder("News Update")
    return {
        "title": article.title,
        "summary": article.summary,
        "url": _safe_http_url(article.url),
        "image_src": image_src,
        "category": article.category,
        "source": article.source or "bbc",
    }


def render_email_html(summaries: list[Summary]) -> str:
    """Render the daily digest as branded, escaped HTML with inlined CSS."""
    template = _jinja_env.get_template("email.html.j2")
    today_date = datetime.now(UTC).strftime("%A, %B %d")
    html = template.render(
        theme=THEME,
        today_date=today_date,
        articles=[_prepare_article(a) for a in summaries],
        has_articles=bool(summaries),
    )
    try:
        import premailer

        return str(
            premailer.transform(
                html,
                keep_style_tags=True,
                cssutils_logging_level=logging.ERROR,
            )
        )
    except Exception as exc:
        logger.debug("premailer inlining skipped or failed: %s", exc)
        return html


def render_email_text(summaries: list[Summary]) -> str:
    """Render the daily digest as plain text."""
    today_date = datetime.now(UTC).strftime("%A, %B %d")
    lines = [f"The Daily Bot - {today_date}", "=" * 40, ""]
    if not summaries:
        lines.append("No news summaries were generated today.")
        return "\n".join(lines)
    for i, s in enumerate(summaries, 1):
        lines.append(f"{i}. {s.title}")
        if s.category:
            lines.append(f"   Category: {s.category.upper()} | Source: {s.source.upper()}")
        lines.append(f"   {s.summary}")
        if s.url:
            lines.append(f"   Read more: {s.url}")
        lines.append("")
    return "\n".join(lines)


def _build_message(
    settings: Settings,
    recipient: str,
    html_body: str,
    text_body: str | None = None,
) -> MIMEMultipart:
    message = MIMEMultipart("alternative")
    today_str = datetime.now(UTC).strftime("%B %d")
    message["Subject"] = f"\u2728 Your Daily Briefing - {today_str}"
    message["From"] = f"The Daily Bot <{settings.sender_email}>"
    message["To"] = recipient
    if text_body:
        message.attach(MIMEText(text_body, "plain", "utf-8"))
    message.attach(MIMEText(html_body, "html", "utf-8"))
    return message


def _open_smtp(settings: Settings) -> smtplib.SMTP_SSL:
    """Open and authenticate an SSL SMTP connection."""
    context = ssl.create_default_context()
    server = smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, context=context)
    conn = server.__enter__() if hasattr(server, "__enter__") else server
    conn.login(settings.sender_email, settings.sender_password.get_secret_value())
    return conn


def send_to_subscriber(
    settings: Settings,
    recipient: str,
    html_body: str,
    text_body: str | None = None,
) -> None:
    """Send the rendered HTML email to a single subscriber."""
    message = _build_message(settings, recipient, html_body, text_body)
    context = ssl.create_default_context()

    try:
        with smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, context=context) as server:
            server.login(settings.sender_email, settings.sender_password.get_secret_value())
            server.sendmail(settings.sender_email, recipient, message.as_string())
        logger.info("Email sent to %s", recipient)
    except smtplib.SMTPAuthenticationError:
        logger.error("SMTP auth failed; check SENDER_PASSWORD")
        raise
    except Exception as exc:
        logger.error("Failed to send to %s: %s", recipient, exc)
        raise


def _send_batch_sync(
    settings: Settings,
    batch: list[str],
    html_body: str,
    text_body: str,
    deadline: datetime | None = None,
) -> list[tuple[str, bool, str | None]]:
    """Send to all recipients in a batch reusing a single authenticated connection."""
    results: list[tuple[str, bool, str | None]] = []
    if not batch:
        return results
    if deadline and datetime.now(UTC) >= deadline:
        return [(email, False, "delivery window closed") for email in batch]

    try:
        connect = partial(
            smtplib.SMTP_SSL,
            settings.smtp_host,
            settings.smtp_port,
            context=ssl.create_default_context(),
        )
        raw_server = connect(timeout=10.0) if deadline else connect()
        server = raw_server.__enter__() if hasattr(raw_server, "__enter__") else raw_server
        server.login(settings.sender_email, settings.sender_password.get_secret_value())
    except smtplib.SMTPAuthenticationError as auth_err:
        logger.error("SMTP auth failed; check SENDER_PASSWORD: %s", auth_err)
        for email in batch:
            results.append((email, False, str(auth_err)))
        raise

    try:
        for index, email in enumerate(batch):
            if deadline and datetime.now(UTC) >= deadline:
                results.extend(
                    (address, False, "delivery window closed") for address in batch[index:]
                )
                break
            message = _build_message(settings, email, html_body, text_body)
            sent = False
            err_msg: str | None = None
            try:
                server.sendmail(settings.sender_email, email, message.as_string())
                sent = True
            except smtplib.SMTPServerDisconnected:
                if deadline:
                    # Gmail might already have accepted the message before the connection dropped.
                    results.append((email, False, "SMTP disconnected; delivery outcome unknown"))
                    results.extend(
                        (address, False, "SMTP connection lost") for address in batch[index + 1 :]
                    )
                    break
                logger.warning("SMTP disconnected sending to %s; reconnecting", email)
                try:
                    raw_server = smtplib.SMTP_SSL(
                        settings.smtp_host,
                        settings.smtp_port,
                        context=ssl.create_default_context(),
                    )
                    server = (
                        raw_server.__enter__() if hasattr(raw_server, "__enter__") else raw_server
                    )
                    server.login(settings.sender_email, settings.sender_password.get_secret_value())
                    server.sendmail(settings.sender_email, email, message.as_string())
                    sent = True
                except Exception as retry_exc:
                    logger.error("Retry send failed for %s: %s", email, retry_exc)
                    err_msg = str(retry_exc)
            except Exception as exc:
                logger.error("Failed to send to %s: %s", email, exc)
                err_msg = str(exc)

            if sent:
                logger.info("Email sent to %s", email)
                results.append((email, True, None))
            else:
                results.append((email, False, err_msg))
    finally:
        try:
            if hasattr(raw_server, "__exit__"):
                raw_server.__exit__(None, None, None)
            else:
                server.quit()
        except Exception:
            pass

    return results


def send_daily_digest(
    settings: Settings,
    summaries: list[Summary],
    subscribers: list[str],
    on_result: ResultCallback | None = None,
) -> tuple[int, int]:
    """Render once, then send to all subscribers in batches with delay.

    `on_result(email, status, error)` is called after every individual send,
    so the caller can persist per-subscriber audit logs.

    Returns (sent_count, failed_count).
    """
    if not subscribers:
        logger.warning("No subscribers to send to; skipping dispatch")
        return 0, 0

    html_body = render_email_html(summaries)
    text_body = render_email_text(summaries)
    logger.info(
        "Dispatching digest to %d subscribers in batches of %d",
        len(subscribers),
        settings.email_batch_size,
    )

    sent = 0
    failed = 0
    batch_size = settings.email_batch_size
    delay = settings.email_batch_delay_seconds

    for start in range(0, len(subscribers), batch_size):
        batch = subscribers[start : start + batch_size]
        try:
            results = _send_batch_sync(settings, batch, html_body, text_body)
        except smtplib.SMTPAuthenticationError as auth_err:
            for email in batch:
                failed += 1
                if on_result:
                    on_result(email, "failed", str(auth_err))
            logger.critical("SMTP authentication failed; aborting remaining batches")
            break

        for email, ok, err in results:
            if ok:
                sent += 1
                if on_result:
                    on_result(email, "sent", None)
            else:
                failed += 1
                if on_result:
                    on_result(email, "failed", err)

        if start + batch_size < len(subscribers):
            time.sleep(delay)

    logger.info("Dispatch complete: %d sent, %d failed", sent, failed)
    return sent, failed


async def send_daily_digest_async(
    settings: Settings,
    summaries: list[Summary],
    subscribers: list[str],
    on_result: ResultCallback | None = None,
    *,
    deadline: datetime | None = None,
) -> tuple[int, int]:
    """Async version of send_daily_digest.

    Uses a thread per batch to reuse a single SMTP connection, while
    running async callbacks on the main event loop.
    """
    if not subscribers:
        logger.warning("No subscribers to send to; skipping dispatch")
        return 0, 0

    html_body = render_email_html(summaries)
    text_body = render_email_text(summaries)
    logger.info(
        "Dispatching digest to %d subscribers in batches of %d (async)",
        len(subscribers),
        settings.email_batch_size,
    )

    sent = 0
    failed = 0
    batch_size = settings.email_batch_size
    delay = settings.email_batch_delay_seconds

    for start in range(0, len(subscribers), batch_size):
        batch = subscribers[start : start + batch_size]
        try:
            results = await asyncio.to_thread(
                _send_batch_sync, settings, batch, html_body, text_body, deadline
            )
        except smtplib.SMTPAuthenticationError as auth_err:
            for email in batch:
                failed += 1
                if on_result:
                    cb = on_result(email, "failed", str(auth_err))
                    if inspect.isawaitable(cb):
                        await cb
            logger.critical("SMTP authentication failed; aborting remaining batches")
            break

        for email, ok, err in results:
            if ok:
                sent += 1
                if on_result:
                    cb = on_result(email, "sent", None)
                    if inspect.isawaitable(cb):
                        await cb
            else:
                failed += 1
                if on_result:
                    cb = on_result(email, "failed", err)
                    if inspect.isawaitable(cb):
                        await cb

        if start + batch_size < len(subscribers):
            await asyncio.sleep(delay)

    logger.info("Async dispatch complete: %d sent, %d failed", sent, failed)
    return sent, failed
