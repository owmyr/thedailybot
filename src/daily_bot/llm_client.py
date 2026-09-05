"""LLM client abstraction for the summarization layer.

The pipeline is provider-agnostic: any client that implements the
:class:`LLMClient` protocol can be passed to :func:`summarize_article`.
This decouples the summarizer and orchestrator from specific model providers
and client implementations.
"""

import asyncio
import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class LLMClient(Protocol):
    """Minimal async interface for an LLM client used by the pipeline.

    Implementations like :class:`daily_bot.summarizer.AsyncGeminiClient` satisfy this protocol.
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
