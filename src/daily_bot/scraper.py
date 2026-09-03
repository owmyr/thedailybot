"""Async web scraper for BBC News (and other sources in the future).

Refactored from the original MyNews.py with:
- httpx.AsyncClient (was: requests sync)
- asyncio.Semaphore-based concurrency control
- Logging instead of print statements
- Type hints using `str | None` syntax
- Cleaner separation between URL discovery and article extraction
"""

from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from .config import Settings
from .models import ScrapedArticle

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)

_RETRYABLE_HTTP_STATUS = frozenset({502, 503, 504})


def normalize_url(url: str | list[str] | None) -> str | None:
    """Coerce a BeautifulSoup attribute into an absolute https URL string."""
    if not url:
        return None
    if isinstance(url, list):
        if not url:
            return None
        url = url[0]

    url_str = str(url).strip()
    if url_str.startswith("//"):
        return "https:" + url_str
    if url_str.startswith(("http://", "https://")):
        return url_str
    return None


_normalize_url = normalize_url


def _extract_article_image(soup: BeautifulSoup) -> str | None:
    """Extract the main article image using prioritized strategies."""
    og_image = soup.find("meta", attrs={"property": "og:image"})
    if og_image:
        url = normalize_url(og_image.get("content"))
        if url:
            return url

    tw_image = soup.find("meta", attrs={"name": "twitter:image"})
    if tw_image:
        url = normalize_url(tw_image.get("content"))
        if url:
            return url

    selectors = [
        "img[data-testid='hero-image']",
        "div[data-component='image-block'] img",
        "figure img",
        "main img",
    ]
    for sel in selectors:
        img = soup.select_one(sel)
        if not img:
            continue

        srcset = img.get("srcset")
        if srcset:
            parts = str(srcset).split(",")
            if parts:
                last_entry = parts[-1].strip().split(" ")[0]
                url = normalize_url(last_entry)
                if url:
                    return url

        url = normalize_url(img.get("src"))
        if url:
            return url

    return None


def _extract_article_text(soup: BeautifulSoup) -> str:
    """Extract the article body text using prioritized strategies."""
    blocks = soup.select("div[data-component='text-block']")
    if not blocks:
        blocks = soup.select("article p")

    paragraphs: list[str] = []
    if blocks:
        for block in blocks:
            if block.name == "p":
                text = block.get_text(strip=True)
                if text:
                    paragraphs.append(text)
            else:
                for p in block.find_all("p"):
                    text = p.get_text(strip=True)
                    if text:
                        paragraphs.append(text)

    if not paragraphs:
        main_content = soup.find("main")
        if main_content:
            for p in main_content.find_all("p"):
                text = p.get_text(strip=True)
                if text and len(text) > 20:
                    paragraphs.append(text)

    if paragraphs:
        return "\n".join(paragraphs)
    return "Could not find article content."


# Metadata sources for the article section, in priority order. The first
# non-empty match wins. BBC uses <meta property="article:section"> on most
# pages; some pages use the older <meta name="article:section"> form.
_SECTION_META_SELECTORS: tuple[tuple[str, str], ...] = (
    ('meta[property="article:section"]', "content"),
    ('meta[name="article:section"]', "content"),
)


def _extract_section(soup: BeautifulSoup) -> str:
    """Extract the article section from page metadata.

    Tries Open Graph ``article:section`` meta tags first, then JSON-LD
    ``articleSection`` blocks. Returns an empty string if no section
    metadata is found.

    The result is the raw section name as it appears in the page (e.g.
    ``"World"``, ``"UK Politics"``). The summarizer maps it to a
    ``VALID_CATEGORIES`` value via ``classify_article``.
    """
    for selector, attr in _SECTION_META_SELECTORS:
        tag = soup.select_one(selector)
        if not tag:
            continue
        raw_value = tag.get(attr)
        value = str(raw_value or "").strip()
        if value:
            return value

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            data = json.loads(script.string or "")
        except (ValueError, TypeError):
            continue
        section = _section_from_jsonld(data)
        if section:
            return section

    return ""


def _section_from_jsonld(data: object) -> str:
    """Pull an ``articleSection`` value out of a JSON-LD payload.

    Handles the common shapes: a top-level dict with ``articleSection``
    (string or list), a @graph wrapper, or a list of nodes. Returns an
    empty string if no section is present.
    """
    candidates: list[object] = []
    if isinstance(data, dict):
        if "@graph" in data and isinstance(data["@graph"], list):
            candidates.extend(data["@graph"])
        candidates.append(data)
    elif isinstance(data, list):
        candidates.extend(data)

    for node in candidates:
        if not isinstance(node, dict):
            continue
        section = node.get("articleSection")
        if isinstance(section, str) and section.strip():
            return section.strip()
        if isinstance(section, list) and section:
            first = section[0]
            if isinstance(first, str) and first.strip():
                return first.strip()
    return ""


def _build_client(settings: Settings) -> httpx.AsyncClient:
    """Build a configured httpx AsyncClient with sensible defaults."""
    return httpx.AsyncClient(
        headers={"User-Agent": DEFAULT_USER_AGENT},
        timeout=httpx.Timeout(settings.http_timeout_seconds),
        limits=httpx.Limits(
            max_connections=settings.http_max_connections,
            max_keepalive_connections=settings.http_max_connections,
        ),
        follow_redirects=True,
    )


async def _get_with_retries(
    client: httpx.AsyncClient,
    url: str,
    retries: int = 2,
) -> httpx.Response:
    """Get a URL, retrying transient transport and gateway failures."""
    for attempt in range(retries + 1):
        try:
            response = await client.get(url)
            if response.status_code in _RETRYABLE_HTTP_STATUS and attempt < retries:
                await asyncio.sleep(2**attempt)
                continue
            response.raise_for_status()
            return response
        except httpx.TransportError:
            if attempt >= retries:
                raise
            await asyncio.sleep(2**attempt)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in _RETRYABLE_HTTP_STATUS or attempt >= retries:
                raise
            await asyncio.sleep(2**attempt)
    raise RuntimeError("HTTP retry loop exhausted")


async def get_top_story_urls_async(
    client: httpx.AsyncClient, homepage_url: str, limit: int
) -> list[str]:
    """Fetch the BBC News homepage and return top story article URLs."""
    logger.info("Fetching top stories from %s", homepage_url)
    try:
        response = await _get_with_retries(client, homepage_url)
    except httpx.HTTPError as exc:
        logger.error("Could not retrieve %s: %s", homepage_url, exc)
        return []

    soup = BeautifulSoup(response.content, "html.parser")
    headlines = soup.find_all("a", href=True)

    unique_urls: list[str] = []
    seen: set[str] = set()

    for tag in headlines:
        raw_href = tag.get("href")
        if not raw_href:
            continue
        href = str(raw_href).strip()
        if "/news/articles/" not in href:
            continue

        absolute_url = urljoin(homepage_url, href)
        if absolute_url in seen:
            continue
        seen.add(absolute_url)
        unique_urls.append(absolute_url)

        if len(unique_urls) >= limit:
            break

    logger.info("Found %d article URLs", len(unique_urls))
    return unique_urls


async def scrape_article_content_async(
    client: httpx.AsyncClient, url: str
) -> ScrapedArticle | None:
    """Scrape a single article and return a ScrapedArticle, or None on failure."""
    try:
        response = await _get_with_retries(client, url)
    except httpx.HTTPError as exc:
        logger.error("Network error scraping %s: %s", url, exc)
        return None
    except Exception:
        logger.exception("Unexpected error scraping %s", url)
        return None

    soup = BeautifulSoup(response.content, "html.parser")

    title_tag = soup.find("h1")
    title = title_tag.get_text(strip=True) if title_tag else "No title found"

    content = _extract_article_text(soup)
    image_url = _extract_article_image(soup)
    section = _extract_section(soup)

    return ScrapedArticle(
        url=url,
        title=title,
        content=content,
        image_url=image_url,
        section=section,
    )
