"""LLM client abstraction for the summarization layer.

The pipeline is provider-agnostic: any client that implements the
:class:`LLMClient` protocol can be passed to :func:`summarize_article`.
This lets the orchestrator mix providers (e.g. Groq for English, Gemini
for Portuguese) without leaking provider-specific code into the
summarizer.
"""

import asyncio
import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class LLMClient(Protocol):
    """Minimal async interface for an LLM client used by the pipeline.

    Both :class:`daily_bot.summarizer.AsyncGeminiClient` and
    :class:`daily_bot.groq_client.AsyncGroqClient` satisfy this protocol.
    The summarizer depends on the interface, not on a concrete class.
    """

    async def generate(self, prompt: str) -> str | None:
        """Generate text for a single prompt.

        Returns the generated string, or ``None`` on failure (quota,
        network, validation, etc.). Implementations should retry on
        transient errors internally before returning ``None``.
        """
        ...

    async def generate_many(self, prompts: list[str], concurrency: int) -> list[str | None]:
        """Generate text for many prompts, bounded by ``concurrency``.

        Returns one result per input prompt, in the same order. ``None``
        entries represent failed generations for that prompt.
        """
        ...


async def generate_many(
    client: LLMClient,
    prompts: list[str],
    concurrency: int,
) -> list[str | None]:
    """Generate text for many prompts concurrently using a semaphore."""
    if not prompts:
        return []
    semaphore = asyncio.Semaphore(concurrency)

    async def _one(prompt: str) -> str | None:
        async with semaphore:
            return await client.generate(prompt)

    return list(await asyncio.gather(*(_one(p) for p in prompts)))


class FallbackLLMClient:
    """Composite client that uses a primary LLM (Gemini) first, falling back to a secondary (Groq).

    When ``primary`` returns a successful summary, it is returned immediately.
    If ``primary`` fails or returns None (such as when Gemini hits quota exhaustion or a 429 latch),
    the client logs a warning, latches failover mode, and delegates the call (and all subsequent
    calls in this run) to ``fallback``.

    If ``fallback`` is None, it acts as a transparent wrapper around ``primary``.
    """

    def __init__(self, primary: LLMClient, fallback: LLMClient | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        self._fallback_active = False

    @property
    def fallback_active(self) -> bool:
        """True if failover mode has been triggered."""
        return self._fallback_active

    def reset_fallback(self) -> None:
        """Reset failover mode to retry primary."""
        self._fallback_active = False

    async def generate(self, prompt: str) -> str | None:
        """Generate text using primary, falling over to fallback on failure."""
        if self._fallback_active and self.fallback is not None:
            return await self.fallback.generate(prompt)

        result = await self.primary.generate(prompt)
        if result:
            return result

        # Primary returned None (quota, network, or other failure)
        if self.fallback is not None:
            primary_name = type(self.primary).__name__
            fallback_name = type(self.fallback).__name__
            logger.warning(
                "Primary LLM (%s) failed or exhausted quota; failing over to fallback (%s)",
                primary_name,
                fallback_name,
            )
            self._fallback_active = True
            return await self.fallback.generate(prompt)

        return None

    async def generate_many(self, prompts: list[str], concurrency: int) -> list[str | None]:
        """Generate text for many prompts concurrently."""
        return await generate_many(self, prompts, concurrency)
