"""Daily orchestration entry point.

Run with:  python -m daily_bot
           python -m daily_bot --retry-failed   # re-summarize only the failed articles from today

Async pipeline:
  1. Load settings, mark health-check start
  2. For each configured news source (default: BBC):
     a. Fetch top story URLs (async)
     b. Skip URLs already summarized today (dedup)
     c. Scrape + summarize remaining articles concurrently (async)
        - Save partial state to Firestore after each article (resilience)
        - Use a circuit breaker to short-circuit repeated failures
  3. Render and persist email template to Firestore
  4. Load subscriber list (sync Firestore read)
  5. Group subscribers by their source preferences and send each group
     a tailored digest containing only their requested sources
  6. Log per-subscriber results and record health-check completion
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
from collections import defaultdict
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import httpx

from . import db, health
from .circuit_breaker import CircuitBreaker
from .config import Settings, load_settings
from .emailer import render_email_html, send_daily_digest_async
from .llm_client import LLMClient
from .models import FAILED_PLACEHOLDER, Summary
from .scraper import _build_client
from .sources import NewsSource, default_registry
from .summarizer import AsyncGeminiClient, classify_article, summarize_article

logger = logging.getLogger("daily_bot")
SAO_PAULO = ZoneInfo("America/Sao_Paulo")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


async def _safe_log(date_str: str, email: str, status: str, error: str | None) -> None:
    """Persist a per-subscriber send result; never raise into the dispatcher."""
    try:
        await asyncio.to_thread(db.log_email_send, date_str, email, status, error)
    except Exception:
        logger.exception("Failed to write email_log entry for %s", email)


_SOURCE_PRIORITY: dict[str, int] = {
    "bbc": 0,
    "g1": 1,
}


def _parse_sources(settings: Settings) -> list[str]:
    """Parse the comma-separated `sources` setting into a clean, prioritized list.

    Sources are ordered according to ``_SOURCE_PRIORITY`` (BBC > G1) so that
    high-priority sources execute first and consume Gemini's fresh daily quota before
    lower-priority sources. Unregistered or unknown sources are placed after.
    """
    raw = [s.strip() for s in settings.sources.split(",") if s.strip()]
    return sorted(raw, key=lambda name: _SOURCE_PRIORITY.get(name.lower(), 99))


def _resolve_source(
    name: str,
    settings: Settings | None = None,
) -> NewsSource | None:
    """Look up a source in the default registry. Returns None on failure."""
    try:
        return default_registry.get(name, settings=settings)
    except KeyError:
        logger.error("Unknown source '%s'. Available: %s", name, default_registry.names())
        return None


def _select_client(
    language: str,
    gemini_client: AsyncGeminiClient,
) -> LLMClient:
    """Route sources to the multi-model Gemini client."""
    return gemini_client


async def _process_one(
    settings: Settings,
    http_client: httpx.AsyncClient,
    source: NewsSource,
    client: LLMClient,
    date_str: str,
    url: str,
    breaker: CircuitBreaker,
) -> Summary | None:
    """Scrape + summarize one article, saving intermediate state on success."""
    if not breaker.allow():
        logger.warning("Circuit open; skipping: %s", url)
        return None

    try:
        article = await source.scrape_article(http_client, url)
    except Exception:
        logger.exception("Scraping crashed for %s", url)
        breaker.record_failure()
        return None
    if not article:
        breaker.record_failure()
        return None

    try:
        summary = await summarize_article(
            client,
            article.content,
            article.title,
            settings,
            language=source.language,
            url=url,
            section=article.section,
            boilerplate=getattr(source, "BOILERPLATE_FILTERS", None),
        )
    except Exception:
        logger.exception("Summarization crashed for %s", url)
        breaker.record_failure()
        return None

    breaker.record_success()

    summary.source = article.source or source.name
    summary.url = url
    summary.image_url = article.image_url or ""
    summary.section = article.section or ""

    try:
        await asyncio.to_thread(
            db.append_summary_transactional,
            date_str,
            summary.model_dump(),
        )
        logger.info(
            "Summarized [%s]: %s [%s]",
            summary.source,
            summary.title,
            summary.category,
        )
    except Exception:
        logger.exception("Failed to persist summary for %s; continuing", url)

    return summary


async def _process_source(
    settings: Settings,
    http_client: httpx.AsyncClient,
    source: NewsSource,
    client: LLMClient,
    date_str: str,
    existing_urls: set[str],
    breaker: CircuitBreaker,
) -> list[Summary]:
    """Fetch, dedup, and process all new articles for a single source."""
    logger.info(
        "[%s] Fetching top story URLs (limit=%d)",
        source.name,
        settings.article_limit,
    )
    try:
        urls = await source.fetch_urls(http_client, settings.article_limit)
    except Exception:
        logger.exception("[%s] fetch_urls crashed", source.name)
        return []

    if not urls:
        logger.warning("[%s] No URLs found; skipping", source.name)
        return []

    new_urls = [u for u in urls if u not in existing_urls]
    if not new_urls:
        logger.info("[%s] All URLs already processed today", source.name)
        return []

    scrape_semaphore = asyncio.Semaphore(settings.scrape_concurrency)
    process_semaphore = asyncio.Semaphore(settings.summarize_concurrency)

    async def _guarded(url: str) -> Summary | None:
        async with process_semaphore, scrape_semaphore:
            return await _process_one(
                settings,
                http_client,
                source,
                client,
                date_str,
                url,
                breaker,
            )

    results = await asyncio.gather(
        *(_guarded(u) for u in new_urls),
        return_exceptions=True,
    )
    summaries: list[Summary] = []
    for result in results:
        if not isinstance(result, Summary | type(None)):
            logger.error("Article task failed: %s", result, exc_info=result)
        elif result is not None:
            summaries.append(result)
    return summaries


async def _retry_failed_articles(
    settings: Settings,
    gemini: AsyncGeminiClient,
    breaker: CircuitBreaker,
    today_str: str,
    existing_summaries: list[Summary],
) -> None:
    """Re-summarize every failed article in today's dailySummaries.

    Used by ``--retry-failed`` mode. Articles that successfully summarized
    before are left untouched. Updates Firestore with the new summaries
    and re-renders the email template at the end.

    Failed articles are prioritized by source (_SOURCE_PRIORITY: BBC > G1)
    so that BBC articles have first access to Gemini quota during retry.
    """
    failed = [s for s in existing_summaries if (s.summary or "").strip() == FAILED_PLACEHOLDER]
    if not failed:
        logger.info("No failed summaries to retry. Exiting.")
        return
    failed.sort(key=lambda s: _SOURCE_PRIORITY.get((s.source or "").lower(), 99))
    logger.info("Found %d failed summaries to retry", len(failed))

    succeeded: list[Summary] = []
    still_failed: list[Summary] = []

    async with _build_client(settings) as http_client:
        for f in failed:
            if not breaker.allow():
                logger.warning(
                    "Circuit open; stopping retry pass at %d/%d", len(succeeded), len(failed)
                )
                break
            source = _resolve_source(f.source, settings) if f.source else None
            if source is None:
                logger.error("Unknown source '%s' for failed article %s; skipping", f.source, f.url)
                still_failed.append(f)
                continue
            if not f.url:
                logger.error("Failed article %s has no URL; cannot re-scrape", f.title)
                still_failed.append(f)
                continue
            try:
                article = await source.scrape_article(http_client, f.url)
            except Exception:
                logger.exception("Re-scrape failed for %s", f.url)
                breaker.record_failure()
                still_failed.append(f)
                continue
            if article is None:
                logger.error("Re-scrape returned None for %s", f.url)
                breaker.record_failure()
                still_failed.append(f)
                continue
            client = _select_client(source.language, gemini)
            try:
                new_summary = await summarize_article(
                    client,
                    article.content,
                    article.title,
                    settings,
                    language=source.language,
                    url=f.url,
                    section=article.section,
                    boilerplate=getattr(source, "BOILERPLATE_FILTERS", None),
                )
            except Exception:
                logger.exception("Re-summarize crashed for %s", f.url)
                breaker.record_failure()
                still_failed.append(f)
                continue
            new_summary.source = f.source or source.name
            new_summary.url = f.url
            # Prefer the freshly-scraped image; fall back to the stored
            # one if the new scrape didn't return an image.
            new_summary.image_url = article.image_url or f.image_url or ""
            # Only replace if the new attempt actually produced something
            if (new_summary.summary or "").strip() and new_summary.summary != FAILED_PLACEHOLDER:
                breaker.record_success()
                succeeded.append(new_summary)
                logger.info(
                    "Retry succeeded [%s]: %s [%s]",
                    new_summary.source,
                    new_summary.title,
                    new_summary.category,
                )
            else:
                breaker.record_failure()
                still_failed.append(f)
                logger.warning("Retry still failed for %s", f.url)

    if not succeeded:
        logger.warning("No retries succeeded. Exiting without touching Firestore.")
        return

    # Replace the old (failed) entries with the new (succeeded) entries
    by_url: dict[str, Summary] = {s.url: s for s in existing_summaries if s.url}
    for s in succeeded:
        if s.url:
            by_url[s.url] = s
    merged = [s for s in by_url.values() if s.title]
    try:
        db.save_summaries(today_str, [s.model_dump() for s in merged])
        logger.info(
            "Replaced %d failed summaries (still failing: %d). Total in Firestore: %d",
            len(succeeded),
            len(still_failed),
            len(merged),
        )
    except Exception:
        logger.exception("Failed to persist retried summaries; exiting")
        return

    # Re-render the email template so latestNews preview reflects new content
    try:
        template_html = render_email_html(merged)
        db.save_latest_template(template_html)
        logger.info("Re-rendered email template saved to Firestore")
    except Exception:
        logger.exception("Failed to re-render email template")

    health.record_run_complete(
        today_str,
        scraped=0,
        summarized=len(merged),
        sent=0,
        failed=len(still_failed),
    )
    logger.info(
        "=== Retry pass complete: %d recovered, %d still failing ===",
        len(succeeded),
        len(still_failed),
    )


async def _collect_sources(
    settings: Settings,
    gemini: AsyncGeminiClient,
    breaker: CircuitBreaker,
    date_str: str,
    existing_urls: set[str],
    source_names: list[str],
) -> list[Summary]:
    new_summaries: list[Summary] = []
    async with _build_client(settings) as http_client:
        for name in source_names:
            source = _resolve_source(name, settings)
            if source is None:
                continue
            client = _select_client(source.language, gemini)
            client_name = type(client).__name__
            logger.info(
                "[%s] routing to %s (language=%s)",
                name,
                client_name,
                source.language,
            )
            try:
                produced = await _process_source(
                    settings,
                    http_client,
                    source,
                    client,
                    date_str,
                    existing_urls,
                    breaker,
                )
            except Exception:
                logger.exception(
                    "[%s] source processing crashed; continuing with others",
                    name,
                )
                continue
            # Mark these URLs as seen so a later source doesn't re-summarize them
            for s in produced:
                if s.url:
                    existing_urls.add(s.url)
            new_summaries.extend(produced)
    return new_summaries


async def run_async(
    settings: Settings,
    retry_failed_only: bool = False,
    dry_run: bool = False,
    to: str = "",
    *,
    morning: bool = False,
) -> None:
    """Execute the full daily pipeline asynchronously.

    Args:
        retry_failed_only: When True, skip the scrape step entirely. Re-summarize
            every article already stored in today's dailySummaries whose
            ``summary`` matches ``FAILED_PLACEHOLDER``. Articles that
            successfully summarized previously are left alone.
        dry_run: When True, run everything (scrape, summarize, render, save
            template to Firestore, build preference groups) but DO NOT call
            ``send_daily_digest_async``. The would-be dispatch is logged
            instead. Useful for local end-to-end testing without spamming
            subscribers. The email template is still saved to
            ``emailTemplates/latest`` so the public preview site reflects
            the rendered content.
        to: When non-empty, send the digest to this email only. Must be an
            existing subscriber; groups that don't contain this address
            are skipped. Use for verifying updated template content without
            spamming the full list.
        morning: Bound preparation and delivery to the São Paulo schedule.
    """
    prep_cutoff = delivery_start = delivery_cutoff = None
    now = datetime.now(UTC)
    if morning:
        now = now.astimezone(SAO_PAULO)
        planned = now.replace(hour=9, minute=37, second=0, microsecond=0)
        delivery_start = planned.replace(hour=10, minute=0)
        prep_cutoff = delivery_start.replace(minute=25)
        delivery_cutoff = delivery_start.replace(minute=30)
        if not planned <= now < delivery_cutoff:
            logger.warning("Morning digest skipped because the run started outside its window")
            return

    today_str = now.strftime("%Y-%m-%d")
    logger.info("=== The Daily Bot starting (date=%s) ===", today_str)

    health.reset_stale_run()
    health.record_run_start(today_str)
    gemini = AsyncGeminiClient(settings)
    logger.info("Gemini multi-model client initialized (models=%s)", settings.gemini_models)
    breaker = CircuitBreaker(
        threshold=settings.circuit_breaker_threshold,
        cooldown_seconds=settings.circuit_breaker_cooldown_seconds,
    )

    try:
        source_names = _parse_sources(settings)
        if not source_names:
            logger.error("No sources configured; aborting")
            return
        logger.info(
            "Configured sources: %s (available: %s)",
            source_names,
            default_registry.names(),
        )

        existing = db.get_existing_summaries(today_str)
        existing_urls: set[str] = set()
        for a in existing:
            if a.get("url"):
                existing_urls.add(str(a["url"]))
        existing_urls_at_start = existing_urls.copy() if morning else set()
        logger.info("Already summarized today: %d articles", len(existing_urls))

        existing_summaries: list[Summary] = []
        for a in existing:
            if a.get("title"):
                s = Summary(**a)
                # Re-derive the category from the latest rules. The classifier
                # expands over time (new title keywords, new URL patterns, new
                # section mappings), and the section is now persisted alongside
                # the summary, so a previously "other"-tagged article can be
                # correctly classified on the next run without re-summarizing.
                s.category = classify_article(
                    title=s.title,
                    url=s.url,
                    section=a.get("section", ""),
                )
                existing_summaries.append(s)

        # Persist the re-derived categories back to Firestore so the
        # public preview (latestNews Cloud Function) and the email template
        # both reflect the latest classifier rules.
        if existing_summaries:
            try:
                db.save_summaries(
                    today_str,
                    [s.model_dump() for s in existing_summaries],
                )
            except Exception:
                logger.exception("Failed to persist re-classified summaries; continuing")

        if retry_failed_only:
            await _retry_failed_articles(settings, gemini, breaker, today_str, existing_summaries)
            return

        try:
            async with asyncio.timeout(
                max(0, (prep_cutoff - datetime.now(UTC)).total_seconds()) if prep_cutoff else None
            ):
                new_summaries = await _collect_sources(
                    settings, gemini, breaker, today_str, existing_urls, source_names
                )
        except TimeoutError:
            if not morning:
                raise
            logger.warning("Preparation cutoff reached; dispatch will use saved stories")
            new_summaries = [
                Summary(**article)
                for article in db.get_existing_summaries(today_str)
                if article.get("title") and article.get("url") not in existing_urls_at_start
            ]

        summaries: list[Summary] = [*existing_summaries, *new_summaries]
        if morning:
            summaries = [
                article
                for article in summaries
                if article.summary.strip() and article.summary.strip() != FAILED_PLACEHOLDER
            ]

        if not summaries:
            logger.error("No summaries produced; aborting dispatch")
            health.record_run_failure(today_str, "no_summaries")
            return

        try:
            template_html = render_email_html(summaries)
            db.save_latest_template(template_html)
            logger.info("Rendered template saved to Firestore")
        except Exception:
            logger.exception("Failed to render/save template; continuing")

        subscribers = db.get_all_subscribers()
        if not subscribers:
            logger.warning("No subscribers in Firestore; nothing to send")
            health.record_run_complete(
                today_str,
                len(new_summaries),
                len(summaries),
                0,
                0,
            )
            return

        summaries_by_source: dict[str, list[Summary]] = defaultdict(list)
        for s in summaries:
            summaries_by_source[s.source].append(s)

        preference_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for sub in subscribers:
            key = tuple(sorted(sub.sources))
            preference_groups[key].append(sub.email)

        if delivery_start:
            await asyncio.sleep(max(0, (delivery_start - datetime.now(UTC)).total_seconds()))

        if delivery_cutoff and datetime.now(UTC) >= delivery_cutoff:
            logger.warning("Morning delivery window closed before dispatch")
            health.record_run_failure(today_str, "morning_delivery_window_closed")
            return

        sent, failed = 0, 0
        total_recipients = 0
        for sources_key, emails in preference_groups.items():
            if delivery_cutoff and datetime.now(UTC) >= delivery_cutoff:
                logger.warning("Morning delivery cutoff reached")
                break
            # --to filter: keep only the requested recipient (must be a
            # real subscriber). If --to is set and this group doesn't
            # contain that address, skip the group entirely.
            if to:
                filtered = [e for e in emails if e.casefold() == to.casefold()]
                if not filtered:
                    logger.info(
                        "[--to %s] skipping group %s (recipient not in this group)",
                        to,
                        sources_key,
                    )
                    continue
                emails = filtered

            relevant_summaries: list[Summary] = []
            for src in sources_key:
                relevant_summaries.extend(summaries_by_source.get(src, []))

            if not relevant_summaries:
                logger.warning(
                    "No summaries for preference group %s; skipping %d subscribers",
                    sources_key,
                    len(emails),
                )
                continue

            if dry_run:
                logger.info(
                    "[DRY-RUN] Would send digest to %d subscribers "
                    "(sources=%s, %d articles) -- SMTP skipped",
                    len(emails),
                    sources_key,
                    len(relevant_summaries),
                )
                for email in emails:
                    logger.info("[DRY-RUN]   -> %s", email)
                total_recipients += len(emails)
                continue

            logger.info(
                "Sending digest to %d subscribers (sources=%s, %d articles)",
                len(emails),
                sources_key,
                len(relevant_summaries),
            )

            group_sent, group_failed = await send_daily_digest_async(
                settings,
                relevant_summaries,
                emails,
                on_result=lambda email, status, error: _safe_log(today_str, email, status, error),
                deadline=delivery_cutoff,
            )
            sent += group_sent
            failed += group_failed

        if dry_run:
            logger.info(
                "=== [DRY-RUN] Run complete: 0 sent, 0 failed "
                "(%d recipients would have received an email) ===",
                total_recipients,
            )
            health.record_run_complete(
                today_str,
                scraped=len(new_summaries),
                summarized=len(summaries),
                sent=0,
                failed=0,
            )
        else:
            health.record_run_complete(
                today_str,
                scraped=len(new_summaries),
                summarized=len(summaries),
                sent=sent,
                failed=failed,
            )
            logger.info("=== Run complete: %d sent, %d failed ===", sent, failed)
    except Exception as exc:
        logger.exception("Unhandled error in pipeline")
        try:
            health.record_run_failure(today_str, str(exc))
        except Exception:
            logger.exception("Failed to record health failure")
        raise


def run(
    settings: Settings,
    retry_failed_only: bool = False,
    dry_run: bool = False,
    to: str = "",
    *,
    morning: bool = False,
) -> None:
    """Synchronous entry point: configure logging, then run the async pipeline.

    Args:
        retry_failed_only: When True, skip scraping and only re-summarize any
            articles stored in today's dailySummaries that have a
            "Summary generation failed." placeholder. Useful after a quota
            exhaustion run.
        dry_run: When True, run the full pipeline (scrape, summarize, render,
            save template) but skip the SMTP dispatch. See ``run_async``.
        to: When non-empty, send the digest to this email only. See ``run_async``.
    """
    _configure_logging(settings.log_level)
    asyncio.run(
        run_async(
            settings,
            retry_failed_only=retry_failed_only,
            dry_run=dry_run,
            to=to,
            morning=morning,
        )
    )


def _email_arg(value: str) -> str:
    if not value:
        return ""
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
        raise argparse.ArgumentTypeError(f"invalid email: {value}")
    return value


def _parse_args(argv: list[str]) -> dict[str, object]:
    """Parse command-line options with standard argparse behavior."""
    parser = argparse.ArgumentParser(
        prog="python -m daily_bot",
        description="Scrape, summarize, and email the daily news digest.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the pipeline but skip SMTP dispatch.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-summarize only failed articles from today.",
    )
    parser.add_argument(
        "--to",
        type=_email_arg,
        default="",
        metavar="EMAIL",
        help="Send only to this existing subscriber.",
    )
    parser.add_argument(
        "--morning",
        action="store_true",
        help="Prepare today's digest and send only from 10:00 to 10:30 in São Paulo.",
    )
    parsed = parser.parse_args(argv)
    if parsed.morning and parsed.retry_failed:
        parser.error("--morning is for full daily runs")
    return {
        "retry_failed_only": parsed.retry_failed,
        "dry_run": parsed.dry_run,
        "to": parsed.to,
        "morning": parsed.morning,
    }


def main() -> None:
    args = _parse_args(sys.argv[1:])
    try:
        settings = load_settings()
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)
    logger_start = logging.getLogger("daily_bot")
    to_email = str(args.get("to", ""))
    is_dry_run = bool(args["dry_run"])
    if to_email and not is_dry_run:
        logger_start.warning(
            "=== --to %s: sending real email to ONE recipient (others skipped) ===",
            to_email,
        )
    elif not is_dry_run:
        logger_start.warning(
            "=== Running in LIVE mode: emails will be sent to all subscribers. "
            "Add --dry-run to skip SMTP dispatch. ==="
        )
    if is_dry_run:
        logger_start.info("=== --dry-run mode: pipeline runs end-to-end, SMTP skipped ===")
    if args["retry_failed_only"]:
        logger_start.info("=== --retry-failed mode: re-summarizing failed articles only ===")
    run(
        settings,
        retry_failed_only=bool(args["retry_failed_only"]),
        dry_run=is_dry_run,
        to=to_email,
        morning=bool(args["morning"]),
    )


if __name__ == "__main__":
    main()
