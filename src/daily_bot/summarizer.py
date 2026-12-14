"""AI summarization via Google Gemini (new google-genai SDK).

Refactored from the previous google.generativeai implementation:
- Uses the new google-genai SDK (with native async support via client.aio)
- AsyncGeminiClient for concurrent calls
- Configurable retries, model, chunk size
- Category allowlist validation
- Honors the API's `retryDelay` hint on 429 quota errors so we don't
  burn retries by sleeping too little (or waste time sleeping too much)
"""

from __future__ import annotations

import asyncio
import logging
import re
import time

from google import genai as _genai
from google.genai import errors as _genai_errors

from .config import Settings
from .llm_client import LLMClient
from .llm_client import generate_many as _generate_many
from .models import FAILED_PLACEHOLDER, Summary

logger = logging.getLogger(__name__)

# Cap the wait time on 429 retries so a single bad day doesn't block
# the pipeline forever. The API sometimes suggests 60s+ for daily-quota
# exhaustion, which isn't worth waiting through.
_RETRY_DELAY_CAP_SECONDS = 65.0


def _parse_retry_delay_seconds(raw: str | int | float | None) -> float | None:
    """Parse a retryDelay value from a Gemini API error.

    The SDK returns the delay as either a string ending in ``s`` (e.g. ``"13s"``)
    or, in some edge cases, a bare number. Returns seconds (float) or None
    if the value can't be parsed.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if s.endswith("s"):
        s = s[:-1].strip()
    try:
        return float(s)
    except ValueError:
        return None


def _extract_retry_delay(exc: _genai_errors.APIError) -> float | None:
    """Best-effort extraction of the API's suggested retry delay from an error.

    Path: ``exc.details["error"]["details"]`` is a list; one entry has
    ``"@type" == "type.googleapis.com/google.rpc.RetryInfo"`` with
    ``"retryDelay"`` like ``"13s"``.
    """
    try:
        details = exc.details
        if not isinstance(details, dict):
            return None
        err = details.get("error", {})
        if not isinstance(err, dict):
            return None
        for entry in err.get("details", []) or []:
            if not isinstance(entry, dict):
                continue
            if "RetryInfo" in str(entry.get("@type", "")):
                return _parse_retry_delay_seconds(entry.get("retryDelay"))
    except (AttributeError, TypeError, KeyError):
        return None
    return None


class AsyncGeminiClient:
    """Thin async wrapper around the new google-genai SDK with multi-model cascading and retries.

    Satisfies the :class:`daily_bot.llm_client.LLMClient` protocol.

    Cascades through ``settings.gemini_models`` in quality-first order:
    ``gemini-3.8-flash`` > ``gemini-3.7-flash`` > ``gemini-3.6-flash`` >
    ``gemini-3.5-flash`` > ``gemini-3.5-flash-lite`` > ``gemini-3.1-flash-lite``.

    - **503 (Model Overloaded / Service Unavailable)**: Retried up to
      ``settings.gemini_busy_retries`` times on the *same model* with
      exponential backoff without failing over prematurely.
    - **429 (Resource Exhausted / Quota Limit)**: Latch the model as exhausted
      for the current run and immediately fail over to the next model in the cascade.
    - **All models exhausted**: If all configured models hit quota limits,
      the client short-circuits subsequent calls and returns ``None``.
    """

    def __init__(self, settings: Settings) -> None:
        self._client = _genai.Client(api_key=settings.google_api_key.get_secret_value())
        self._models: list[str] = list(settings.gemini_models)
        self._active_model_idx: int = 0
        self._exhausted_models: set[str] = set()
        self._retries = settings.gemini_retries
        self._busy_retries = settings.gemini_busy_retries
        self._request_timeout = settings.gemini_request_timeout_seconds
        self._min_interval = settings.gemini_min_call_interval_seconds
        self._last_call_at: float | None = None
        self._throttle_lock = asyncio.Lock()
        self._model_lock = asyncio.Lock()

    @property
    def current_model(self) -> str:
        """Return the currently active Gemini model name."""
        if self._active_model_idx < len(self._models):
            return self._models[self._active_model_idx]
        return self._models[-1]

    @property
    def _model(self) -> str:
        """Backwards-compatibility alias for the current model."""
        return self.current_model

    @_model.setter
    def _model(self, val: str) -> None:
        """Backwards-compatibility setter for tests."""
        self._models = [val]
        self._active_model_idx = 0
        self._exhausted_models.clear()

    @property
    def quota_exhausted(self) -> bool:
        """True when all models in the cascade have exhausted their quotas."""
        return len(self._exhausted_models) >= len(self._models)

    def reset_quota_exhausted(self) -> None:
        """Clear the quota-exhausted state and reset to the top-tier model."""
        self._exhausted_models.clear()
        self._active_model_idx = 0

    async def _advance_model(self, failed_model: str) -> str | None:
        """Mark `failed_model` as exhausted and advance `_active_model_idx`."""
        async with self._model_lock:
            self._exhausted_models.add(failed_model)
            while (
                self._active_model_idx < len(self._models)
                and self._models[self._active_model_idx] in self._exhausted_models
            ):
                self._active_model_idx += 1

            if self._active_model_idx < len(self._models):
                next_model = self._models[self._active_model_idx]
                logger.warning(
                    "Failing over from '%s' to '%s' (%d/%d models remaining)",
                    failed_model,
                    next_model,
                    len(self._models) - self._active_model_idx,
                    len(self._models),
                )
                return next_model
            return None

    async def _throttle(self) -> None:
        """Sleep just enough so consecutive calls respect ``_min_interval``."""
        if self._min_interval <= 0:
            return
        async with self._throttle_lock:
            if self._last_call_at is not None:
                elapsed = time.monotonic() - self._last_call_at
                wait = self._min_interval - elapsed
                if wait > 0:
                    await asyncio.sleep(wait)
            self._last_call_at = time.monotonic()

    async def generate(self, prompt: str) -> str | None:
        """Generate text from a prompt, cascading through models on quota exhaustion."""
        while True:
            async with self._model_lock:
                if self.quota_exhausted or self._active_model_idx >= len(self._models):
                    return None
                model = self._models[self._active_model_idx]

            busy_attempts = 0
            general_attempts = 0

            while True:
                await self._throttle()
                try:
                    async with asyncio.timeout(self._request_timeout):
                        response = await self._client.aio.models.generate_content(
                            model=model,
                            contents=prompt,
                        )
                    self._last_call_at = time.monotonic()
                    text = getattr(response, "text", None)
                    if text:
                        return str(text).strip()
                    logger.warning("Gemini model '%s' returned empty text", model)
                    general_attempts += 1
                    if general_attempts >= self._retries:
                        break
                    await asyncio.sleep(2 * general_attempts)
                except _genai_errors.APIError as exc:
                    code = getattr(exc, "code", None)
                    status = getattr(exc, "status", "")

                    is_busy = (
                        code == 503
                        or "UNAVAILABLE" in str(status)
                        or "OVERLOADED" in str(status).upper()
                    )
                    is_quota = (
                        code == 429
                        or "RESOURCE_EXHAUSTED" in str(status)
                        or "QUOTA" in str(status).upper()
                    )

                    if is_busy:
                        busy_attempts += 1
                        if busy_attempts <= self._busy_retries:
                            wait = min(2.0**busy_attempts, 32.0)
                            logger.warning(
                                "Gemini model '%s' busy/overloaded (attempt %d/%d, code=%s): %s "
                                "-- sleeping %.1fs before retry on same model",
                                model,
                                busy_attempts,
                                self._busy_retries,
                                code,
                                str(exc)[:160],
                                wait,
                            )
                            await asyncio.sleep(wait)
                            continue
                        logger.error(
                            "Gemini model '%s' busy retries exhausted (%d attempts); advancing model",
                            model,
                            self._busy_retries,
                        )
                        break

                    if is_quota:
                        logger.warning(
                            "Gemini model '%s' quota exhausted (code=%s, status=%s): %s. "
                            "Failing over to next model.",
                            model,
                            code,
                            status,
                            str(exc)[:160],
                        )
                        break

                    # Other transient API errors (e.g. 500, network)
                    general_attempts += 1
                    if general_attempts < self._retries:
                        wait = 2.0 * general_attempts
                        logger.warning(
                            "Gemini API error (attempt %d/%d, model=%s, code=%s, status=%s): %s "
                            "-- sleeping %.1fs before retry",
                            general_attempts,
                            self._retries,
                            model,
                            code,
                            status,
                            str(exc)[:160],
                            wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    logger.error(
                        "Gemini model '%s' retries exhausted for error code=%s; advancing model",
                        model,
                        code,
                    )
                    break
                except Exception as exc:
                    if isinstance(exc, TimeoutError) and self._request_timeout is not None:
                        logger.warning(
                            "Gemini model '%s' request timed out after %.1fs; advancing model",
                            model,
                            self._request_timeout,
                        )
                        break
                    general_attempts += 1
                    logger.exception(
                        "Unexpected Gemini error (attempt %d/%d, model=%s)",
                        general_attempts,
                        self._retries,
                        model,
                    )
                    if general_attempts < self._retries:
                        await asyncio.sleep(2.0 * general_attempts)
                        continue
                    break

            # Model did not succeed. Advance to the next model in the cascade.
            next_model = await self._advance_model(model)
            if next_model is None:
                logger.error("All configured Gemini models exhausted; generation failed.")
                return None

    async def generate_many(self, prompts: list[str], concurrency: int) -> list[str | None]:
        """Generate text for multiple prompts concurrently, bounded by `concurrency`."""
        return await _generate_many(self, prompts, concurrency)


def clean_article_text(
    text: str,
    boilerplate: tuple[str, ...] | list[str] | None = None,
) -> str:
    """Remove junk, timestamps, boilerplate, duplicates."""
    lines = text.split("\n")
    cleaned: list[str] = []

    for line in lines:
        ln = line.strip()
        if not ln:
            continue
        if re.match(r"^\d{1,2}:\d{2}(\s*(GMT|BST))?$", ln):
            continue
        if boilerplate and any(b in ln for b in boilerplate):
            continue
        cleaned.append(ln)

    final = list(dict.fromkeys(cleaned))
    return "\n".join(final)


def chunk_text(text: str, max_words: int) -> list[str]:
    """Split text into safe word-bounded chunks for the LLM."""
    words = text.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _language_prefix(language: str) -> str:
    """Return an instruction prefix that asks Gemini to write in the given language.

    Returns an empty string for the default English case so existing behavior
    is preserved.
    """
    if language == "pt-BR":
        return "IMPORTANTE: Escreva o resumo inteiramente em português do Brasil.\n\n"
    return ""


def _build_chunk_prompt(idx: int, chunk: str, language: str = "en") -> str:
    prefix = _language_prefix(language)
    return f"""
{prefix}You are a professional news summarizer.

Summarize the following portion of the provided article
in a neutral, objective newsroom tone in about 80-120 words.

PORTION {idx}:
{chunk}
"""


def _build_final_prompt(title: str, combined: str, language: str = "en") -> str:
    prefix = _language_prefix(language)
    return f"""
{prefix}You are a professional news summarizer.

You are given several partial summaries of the provided article.
Using them, write a single coherent summary of the entire article
in about 120-180 words, in a neutral, factual, newsroom tone.

TITLE:
{title}

PARTIAL SUMMARIES:
{combined}

Return only the final summary text, with no headings or bullet points.
"""


def _build_fallback_prompt(title: str, cleaned: str, language: str = "en") -> str:
    prefix = _language_prefix(language)
    return f"""
{prefix}You are a professional news summarizer.

Summarize the following news article in a neutral, objective newsroom tone
in about 120-180 words. Focus on key facts, context, and major developments.
Avoid commentary, opinion, or meta text.

TITLE:
{title}

ARTICLE:
{cleaned}
"""


# URL substrings → category. Order matters: first match wins. More specific
# patterns go first so e.g. /news/uk-politics resolves to "politics" before
# the bare /news/uk check.
_URL_CATEGORY_RULES: tuple[tuple[str, str], ...] = (
    # BBC News URL patterns (www.bbc.com/news/<section>/...)
    ("/news/uk-politics", "politics"),
    ("/news/politics", "politics"),
    ("/news/world", "world"),
    ("/news/business", "business"),
    ("/news/technology", "tech"),
    ("/news/science", "science"),
    ("/news/health", "health"),
    ("/news/uk", "uk"),
    ("/news/europe", "europe"),
    # G1 URL patterns (g1.globo.com/<section>/noticia/...)
    ("/g1-globo-de/", "world"),  # international edition
    ("/ciencia-e-saude/", "science"),
    ("/ciencia/", "science"),  # pure science section (e.g. planetary alignment)
    ("/tecnologia/", "tech"),
    ("/economia/", "business"),
    ("/negocios/", "business"),
    ("/mercados/", "business"),
    ("/agro/", "business"),  # agribusiness
    ("/bemestar/", "health"),
    ("/politica/", "politics"),
    ("/saude/", "health"),
    ("/mundo/", "world"),
    ("/internacional/", "world"),
    ("/educacao/", "other"),  # no education category
    ("/natureza/", "science"),  # nature → science
    ("/carros/", "other"),  # no cars category
    ("/concursos-e-emprego/", "business"),  # jobs → business
    ("/turismo-e-viagem/", "other"),
    ("/esporte/", "other"),  # no sport category; fall through to "other"
)

# Section name → category. Used when a source provides the section via
# page metadata (e.g. BBC <meta property="article:section">). Maps the
# raw section name (lowercased) to a VALID_CATEGORIES value.
#
# Compound names like "UK Politics" or "US & Canada" are matched by
# substring check in classify_article() after the exact-match lookup
# fails. Order in this dict is preserved as the iteration order for the
# substring fallback.
_SECTION_CATEGORY_MAP: dict[str, str] = {
    "uk": "uk",
    "uk politics": "politics",
    "politics": "politics",
    "world": "world",
    "international": "world",
    "us & canada": "world",
    "business": "business",
    "technology": "tech",
    "tech": "tech",
    "science": "science",
    "health": "health",
    "europe": "europe",
}

# Title keywords → category. Used as a fallback when the URL doesn't match.
# Order matters: more specific phrases AND country/region terms come first
# so e.g. "UK government" → "uk" beats "government" → "politics".
_TITLE_CATEGORY_RULES: tuple[tuple[str, str], ...] = (
    # Business / market phrases MUST come before generic world keywords like
    # "crash" — "Stock market crash" should be business, not world.
    # Business
    ("stock market", "business"),
    ("wall street", "business"),
    ("interest rate", "business"),
    ("tariff", "business"),
    ("oil price", "business"),
    # World/region (most specific, must beat generic politics keywords)
    ("jerusalem", "world"),
    ("israel", "world"),
    ("gaza", "world"),
    ("palestinian", "world"),
    ("iran", "world"),
    ("russia", "world"),
    ("ukraine", "world"),
    ("china", "world"),
    ("korea", "world"),
    ("japan", "world"),
    ("india", "world"),
    ("texas", "world"),
    ("california", "world"),
    ("florida", "world"),
    ("mexico", "world"),
    ("canada", "world"),
    ("brazil", "world"),
    ("argentina", "world"),
    ("africa", "world"),
    ("migrant", "world"),
    ("crash", "world"),
    ("rescue", "world"),
    ("earthquake", "world"),
    ("flood", "world"),
    ("storm", "world"),
    ("britain", "uk"),
    ("british", "uk"),
    ("england", "uk"),
    ("scotland", "uk"),
    ("wales", "uk"),
    (" uk ", "uk"),
    ("european union", "europe"),
    ("brussels", "europe"),
    ("europe ", "europe"),
    (" eu ", "europe"),
    ("eu)", "europe"),
    # Health (specific phrases first)
    ("cancer", "health"),
    ("diagnosis", "health"),
    ("covid-19", "health"),
    ("covid", "health"),
    ("vaccine", "health"),
    ("vaccination", "health"),
    ("hospital", "health"),
    ("doctor", "health"),
    ("patient", "health"),
    ("bipolar", "health"),
    ("depression", "health"),
    ("mental health", "health"),
    ("surgery", "health"),
    ("transplant", "health"),
    # Science
    ("climate change", "science"),
    ("artificial intelligence", "tech"),
    ("machine learning", "tech"),
    ("quantum", "science"),
    ("nasa", "science"),
    # Science: astronomy / planetary / space
    ("planeta", "science"),
    ("alinhamento", "science"),
    ("astronomia", "science"),
    ("galáxia", "science"),
    ("galaxia", "science"),
    ("telescópio", "science"),
    ("telescopio", "science"),
    ("buraco negro", "science"),
    ("spacex", "science"),
    ("mars ", "science"),
    # Tech
    ("startup", "tech"),
    ("software", "tech"),
    ("chip", "tech"),
    ("openai", "tech"),
    ("tech giant", "tech"),
    # Business
    ("stock market", "business"),
    ("wall street", "business"),
    ("interest rate", "business"),
    ("tariff", "business"),
    ("oil price", "business"),
    # Politics
    ("parliament", "politics"),
    ("election", "politics"),
    ("government", "politics"),
    ("minister", "politics"),
    ("president", "politics"),
    ("congress", "politics"),
    ("senate", "politics"),
    ("white house", "politics"),
    ("trump", "politics"),
    ("biden", "politics"),
    ("lawyers", "politics"),
    ("defence", "politics"),
    ("trial", "politics"),
    ("court", "politics"),
    ("judge", "politics"),
    ("verdict", "politics"),
    # Brazilian political titles (G1 carries heavy domestic politics)
    ("deputado", "politics"),
    ("deputada", "politics"),
    ("vereador", "politics"),
    ("vereadora", "politics"),
    ("senador", "politics"),
    ("senadora", "politics"),
    ("ministro ", "politics"),
    ("ministra ", "politics"),
    ("lula", "politics"),
    ("bolsonaro", "politics"),
    ("pt ", "politics"),
    ("pl ", "politics"),
    ("pf ", "politics"),  # Policia Federal operations on politicians
    ("stf", "politics"),
    ("tse", "politics"),
    # Generic fallbacks
    ("inflation", "business"),
    ("economy", "business"),
    ("gdp", "business"),
    ("research", "science"),
    ("space", "science"),
)


def classify_article(title: str = "", url: str = "", section: str = "") -> str:
    """Classify an article into one of VALID_CATEGORIES without an API call.

    Three tiers of evidence, tried in order:

    1. **URL patterns** — G1 URLs embed the section path
       (``/politica/``, ``/economia/``). Most reliable for G1.
    2. **Source-provided section** — BBC article HTML embeds the section
       in ``<meta property="article:section">`` (e.g. ``"World"``,
       ``"UK Politics"``). The ``section`` argument is the raw value
       extracted during scraping. Reliable for BBC, no-op for G1.
    3. **Title keywords** — fallback when the above don't match.
       Handles ambiguous cases and unusual URLs.

    Returns ``"other"`` if nothing matches. Never costs an API call.
    """
    url_lower = (url or "").lower()
    title_lower = (title or "").lower()
    # Pad title with spaces for safe substring matching at word boundaries
    # (e.g. "uk " so it doesn't match "Ukraine").
    title_padded = f" {title_lower} "

    # 1. URL pattern
    for pattern, category in _URL_CATEGORY_RULES:
        if pattern in url_lower:
            return category

    # 2. Source-provided section
    if section:
        normalized = section.strip().lower()
        if normalized in _SECTION_CATEGORY_MAP:
            return _SECTION_CATEGORY_MAP[normalized]
        # Partial match for compound section names like "UK Politics Live".
        # Iterate the longest keys first so "uk politics" wins over "uk".
        for section_name, category in sorted(
            _SECTION_CATEGORY_MAP.items(), key=lambda kv: len(kv[0]), reverse=True
        ):
            if section_name and section_name in normalized:
                return category

    # 3. Title keywords
    for keyword, category in _TITLE_CATEGORY_RULES:
        if keyword in title_padded:
            return category

    return "other"


async def summarize_article(
    client: LLMClient,
    article_text: str,
    title: str,
    settings: Settings,
    language: str = "en",
    url: str = "",
    section: str = "",
    boilerplate: tuple[str, ...] | list[str] | None = None,
) -> Summary:
    """Summarize an article using chunk-merge strategy with a fallback path.

    For short articles (one chunk or none) we skip the chunk-merge step
    entirely and use the fallback prompt in a single API call. For longer
    articles we chunk, summarize each chunk concurrently, then merge.

    Category classification is deterministic (URL patterns + source
    section + title keyword matching) so the pipeline does not spend an
    API call on a cosmetic label.
    """
    cleaned = clean_article_text(article_text or "", boilerplate=boilerplate)
    if len(cleaned.split()) < settings.summary_min_words:
        cleaned += "\n(Note: Article text is short; summary may be limited.)"

    chunks = chunk_text(cleaned, settings.chunk_max_words)

    if not chunks:
        # Defensive: chunk_text returns [] only if cleaned is empty, which
        # the summary_min_words guard above should prevent. If a future
        # config change (e.g. summary_min_words=0) ever makes this reachable,
        # don't send Gemini a prompt asking it to summarize a meta-note.
        return Summary(
            title=title,
            summary=FAILED_PLACEHOLDER,
            category=classify_article(title=title, url=url, section=section),
        )

    if len(chunks) <= 1:
        # Short article: one call, no merge step. Saves an API call
        # compared to the previous "chunk then merge" path.
        fallback = await client.generate(_build_fallback_prompt(title, cleaned, language))
        summary_text = fallback or FAILED_PLACEHOLDER
    else:
        # Long article: chunk → merge. Chunks are summarized concurrently
        # (bounded by summarize_concurrency).
        prompts = [_build_chunk_prompt(i, c, language) for i, c in enumerate(chunks, start=1)]
        partials = await client.generate_many(prompts, settings.summarize_concurrency)
        partial_summaries = [p for p in partials if p]
        if not partial_summaries:
            # Chunking returned no usable partials; fall back to a single call.
            fallback = await client.generate(_build_fallback_prompt(title, cleaned, language))
            summary_text = fallback or FAILED_PLACEHOLDER
        else:
            combined = "\n\n".join(partial_summaries)
            final = await client.generate(_build_final_prompt(title, combined, language))
            summary_text = final or FAILED_PLACEHOLDER

    category = classify_article(title=title, url=url, section=section)

    return Summary(title=title, summary=summary_text, category=category)
