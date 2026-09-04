"""Unit tests for FallbackLLMClient."""

from __future__ import annotations

from daily_bot.llm_client import FallbackLLMClient


class _StubClient:
    def __init__(self, responses: list[str | None]) -> None:
        self.responses = list(responses)
        self.calls: list[str] = []

    async def generate(self, prompt: str) -> str | None:
        self.calls.append(prompt)
        if self.responses:
            return self.responses.pop(0)
        return None

    async def generate_many(self, prompts: list[str], concurrency: int) -> list[str | None]:
        results: list[str | None] = []
        for p in prompts:
            results.append(await self.generate(p))
        return results


async def test_fallback_client_primary_success():
    """When primary succeeds, return primary result and do not invoke fallback."""
    primary = _StubClient(["Primary summary"])
    fallback = _StubClient(["Fallback summary"])
    client = FallbackLLMClient(primary=primary, fallback=fallback)

    result = await client.generate("test prompt")

    assert result == "Primary summary"
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0
    assert client.fallback_active is False


async def test_fallback_client_primary_none_triggers_failover():
    """When primary returns None, fail over to fallback and latch failover."""
    primary = _StubClient([None])
    fallback = _StubClient(["Fallback summary"])
    client = FallbackLLMClient(primary=primary, fallback=fallback)

    result = await client.generate("test prompt")

    assert result == "Fallback summary"
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1
    assert client.fallback_active is True


async def test_fallback_client_primary_empty_triggers_failover():
    """When primary returns empty string, treat as failure and trigger failover."""
    primary = _StubClient([""])
    fallback = _StubClient(["Fallback summary"])
    client = FallbackLLMClient(primary=primary, fallback=fallback)

    result = await client.generate("test prompt")

    assert result == "Fallback summary"
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1
    assert client.fallback_active is True


async def test_fallback_client_latches_failover_for_subsequent_calls():
    """Once failover triggers, subsequent calls skip primary entirely."""
    primary = _StubClient([None, "Would succeed if called"])
    fallback = _StubClient(["Fallback 1", "Fallback 2"])
    client = FallbackLLMClient(primary=primary, fallback=fallback)

    res1 = await client.generate("prompt 1")
    assert res1 == "Fallback 1"
    assert client.fallback_active is True
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1

    # Second call should go straight to fallback
    res2 = await client.generate("prompt 2")
    assert res2 == "Fallback 2"
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 2


async def test_fallback_client_reset_fallback():
    """reset_fallback() clears failover state and re-enables primary."""
    primary = _StubClient([None, "Primary recovered"])
    fallback = _StubClient(["Fallback 1"])
    client = FallbackLLMClient(primary=primary, fallback=fallback)

    res1 = await client.generate("prompt 1")
    assert res1 == "Fallback 1"
    assert client.fallback_active is True

    client.reset_fallback()
    assert client.fallback_active is False

    res2 = await client.generate("prompt 2")
    assert res2 == "Primary recovered"
    assert len(primary.calls) == 2


async def test_fallback_client_no_fallback_configured():
    """When fallback is None and primary fails, return None cleanly."""
    primary = _StubClient([None])
    client = FallbackLLMClient(primary=primary, fallback=None)

    result = await client.generate("prompt")
    assert result is None
    assert client.fallback_active is False


async def test_fallback_client_both_fail():
    """When both primary and fallback fail, return None."""
    primary = _StubClient([None])
    fallback = _StubClient([None])
    client = FallbackLLMClient(primary=primary, fallback=fallback)

    result = await client.generate("prompt")
    assert result is None
    assert client.fallback_active is True


async def test_fallback_client_generate_many():
    """generate_many runs prompts through FallbackLLMClient with failover."""
    primary = _StubClient(["Primary 1", None])
    fallback = _StubClient(["Fallback 2"])
    client = FallbackLLMClient(primary=primary, fallback=fallback)

    results = await client.generate_many(["p1", "p2"], concurrency=1)
    assert results == ["Primary 1", "Fallback 2"]
    assert client.fallback_active is True
