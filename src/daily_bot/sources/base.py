"""NewsSource Protocol and SourceRegistry.

A NewsSource is anything that can:
  - Tell us its name (used as a stable identifier in stored data)
  - Provide a list of top story URLs
  - Scrape a single article from one of those URLs

Implementations subclass NewsSource and override the abstract methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, cast

import httpx

from ..models import ScrapedArticle

if TYPE_CHECKING:
    from ..config import Settings


class NewsSource(ABC):
    """Abstract base class for news scrapers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The source's stable identifier (e.g. 'bbc', 'g1')."""
        ...

    @property
    def language(self) -> str:
        """The primary language of the source articles as an IETF tag.

        Defaults to ``"en"``. Sources serving content in other languages
        (e.g. ``"pt-BR"`` for G1) should override this property so the
        summarization layer generates summaries in the matching language.
        """
        return "en"

    @abstractmethod
    async def fetch_urls(self, client: httpx.AsyncClient, limit: int) -> list[str]:
        """Return up to `limit` article URLs from this source's front page."""
        ...

    @abstractmethod
    async def scrape_article(self, client: httpx.AsyncClient, url: str) -> ScrapedArticle | None:
        """Scrape a single article. Return None on failure."""
        ...


class SourceRegistry:
    """Maps source names to their concrete NewsSource classes.

    The registry pattern lets new sources be added without changing
    the orchestrator: register a class, then add its name to the
    `sources` setting in config.
    """

    def __init__(self) -> None:
        self._sources: dict[str, type[NewsSource]] = {}

    def register(self, name: str, source_class: type[NewsSource]) -> None:
        """Register a source class under a name.

        Raises ValueError if the class doesn't implement the required interface.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("Source name must be a non-empty string")
        if not issubclass(source_class, NewsSource):
            raise ValueError(f"{source_class.__name__} must subclass NewsSource")
        self._sources[name] = source_class

    def unregister(self, name: str) -> None:
        """Remove a source from the registry."""
        self._sources.pop(name, None)

    def get(self, name: str, settings: Settings | None = None) -> NewsSource:
        """Instantiate and return the source registered under `name`.

        Raises KeyError if the name is not registered.
        """
        if name not in self._sources:
            raise KeyError(f"Unknown news source: '{name}'. Available: {sorted(self._sources)}")
        source_class = self._sources[name]
        if settings is not None:
            import inspect

            if "settings" in inspect.signature(source_class).parameters:
                source_factory: Any = source_class
                return cast(NewsSource, source_factory(settings=settings))
        return source_class()

    def names(self) -> list[str]:
        """Return a sorted list of registered source names."""
        return sorted(self._sources)

    def __contains__(self, name: str) -> bool:
        return name in self._sources

    def __len__(self) -> int:
        return len(self._sources)


# Global default registry. Import this to add new sources.
default_registry = SourceRegistry()
