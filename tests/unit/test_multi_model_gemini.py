"""Unit tests for AsyncGeminiClient multi-model cascading and error recovery."""

from __future__ import annotations

from types import SimpleNamespace

from daily_bot.config import Settings
from daily_bot.summarizer import AsyncGeminiClient


def _settings(models: list[str] | None = None, busy_retries: int = 6) -> Settings:
    return Settings(
        google_api_key="test-api-key",
        firebase_credentials="{}",
        sender_email="a@b.c",
        sender_password="x" * 16,
        gemini_models=models
        or [
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ],
        gemini_busy_retries=busy_retries,
        gemini_retries=3,
        gemini_min_call_interval_seconds=0.0,
    )


def _make_api_error(code: int, status: str, retry_delay: str | None = None) -> Exception:
    from google.genai import errors as _genai_errors

    details_list: list[dict] = []
    if retry_delay is not None:
        details_list.append(
            {
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": retry_delay,
            }
        )
    response_json = {
        "error": {
            "code": code,
            "status": status,
            "details": details_list,
        }
    }
    cls = _genai_errors.ClientError if 400 <= code < 500 else _genai_errors.ServerError
    return cls(code, response_json, response=None)


def _make_quota_error() -> Exception:
    return _make_api_error(429, "RESOURCE_EXHAUSTED")


def _make_busy_error() -> Exception:
    return _make_api_error(503, "UNAVAILABLE")


class _StubClient:
    """Drop-in for google.genai.Client allowing controllable responses/errors per model."""

    def __init__(
        self,
        model_responses: dict[str, list[str | Exception]] | None = None,
        default_responses: list[str | Exception] | None = None,
    ) -> None:
        self.model_responses = {k: list(v) for k, v in (model_responses or {}).items()}
        self.default_responses = list(default_responses or [])
        self.calls: list[dict[str, str]] = []

        self.aio = SimpleNamespace()
        self.aio.models = SimpleNamespace()
        self.aio.models.generate_content = self._generate_content

    async def _generate_content(self, model: str, contents: str) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents})
        resp: str | Exception | None = None
        if self.model_responses.get(model):
            resp = self.model_responses[model].pop(0)
        elif self.default_responses:
            resp = self.default_responses.pop(0)
        else:
            raise RuntimeError(f"No scripted response for model {model}")

        if isinstance(resp, Exception):
            raise resp
        return SimpleNamespace(text=resp)


async def test_multi_model_primary_success():
    """Primary model (gemini-3.8-flash) succeeds; fallback models are never invoked."""
    settings = _settings()
    client = AsyncGeminiClient(settings)
    stub = _StubClient(
        model_responses={
            "gemini-3.8-flash": ["Summary from 3.8"],
        }
    )
    client._client = stub  # type: ignore[assignment]

    result = await client.generate("test prompt")
    assert result == "Summary from 3.8"
    assert len(stub.calls) == 1
    assert stub.calls[0]["model"] == "gemini-3.8-flash"
    assert client.current_model == "gemini-3.8-flash"
    assert client.quota_exhausted is False


async def test_multi_model_cascades_on_429_quota():
    """On 429 quota error, client latches 3.8-flash as exhausted and fails over to 3.7-flash."""
    settings = _settings()
    client = AsyncGeminiClient(settings)
    stub = _StubClient(
        model_responses={
            "gemini-3.8-flash": [_make_quota_error()],
            "gemini-3.7-flash": ["Summary from 3.7"],
        }
    )
    client._client = stub  # type: ignore[assignment]

    result = await client.generate("test prompt")
    assert result == "Summary from 3.7"
    assert len(stub.calls) == 2
    assert stub.calls[0]["model"] == "gemini-3.8-flash"
    assert stub.calls[1]["model"] == "gemini-3.7-flash"
    assert client.current_model == "gemini-3.7-flash"

    # Subsequent call starts directly on 3.7-flash without re-trying 3.8-flash
    stub.model_responses["gemini-3.7-flash"] = ["Second summary from 3.7"]
    result2 = await client.generate("second prompt")
    assert result2 == "Second summary from 3.7"
    assert len(stub.calls) == 3
    assert stub.calls[2]["model"] == "gemini-3.7-flash"


async def test_multi_model_cascades_through_multiple_models():
    """When multiple models hit 429, cascades through until a healthy model is reached."""
    settings = _settings(models=["m1", "m2", "m3"])
    client = AsyncGeminiClient(settings)
    stub = _StubClient(
        model_responses={
            "m1": [_make_quota_error()],
            "m2": [_make_quota_error()],
            "m3": ["Summary from m3"],
        }
    )
    client._client = stub  # type: ignore[assignment]

    result = await client.generate("prompt")
    assert result == "Summary from m3"
    assert [c["model"] for c in stub.calls] == ["m1", "m2", "m3"]
    assert client.current_model == "m3"


async def test_multi_model_all_exhausted_returns_none():
    """When all models in the cascade hit 429, returns None and latches quota_exhausted."""
    settings = _settings(models=["m1", "m2"])
    client = AsyncGeminiClient(settings)
    stub = _StubClient(
        model_responses={
            "m1": [_make_quota_error()],
            "m2": [_make_quota_error()],
        }
    )
    client._client = stub  # type: ignore[assignment]

    result = await client.generate("prompt")
    assert result is None
    assert client.quota_exhausted is True

    # Immediate short-circuit on next call without network request
    pre = len(stub.calls)
    result2 = await client.generate("prompt 2")
    assert result2 is None
    assert len(stub.calls) == pre


async def test_multi_model_reset_quota_exhausted():
    """reset_quota_exhausted() resets back to the top model."""
    settings = _settings(models=["m1", "m2"])
    client = AsyncGeminiClient(settings)
    stub = _StubClient(
        model_responses={
            "m1": [_make_quota_error()],
            "m2": ["Success on m2"],
        }
    )
    client._client = stub  # type: ignore[assignment]

    await client.generate("p1")
    assert client.current_model == "m2"

    client.reset_quota_exhausted()
    assert client.current_model == "m1"
    assert client.quota_exhausted is False


async def test_503_busy_error_retries_on_same_model_without_switching():
    """503 busy error retries up to busy_retries on the SAME model, never switching prematurely."""
    settings = _settings(models=["m1", "m2"], busy_retries=3)
    client = AsyncGeminiClient(settings)

    # 503 twice, then succeeds on 3rd attempt
    stub = _StubClient(
        model_responses={
            "m1": [_make_busy_error(), _make_busy_error(), "Recovered on m1"],
        }
    )
    client._client = stub  # type: ignore[assignment]

    result = await client.generate("prompt")
    assert result == "Recovered on m1"
    assert len(stub.calls) == 3
    # All 3 calls were made to m1! m2 was NEVER touched.
    assert all(c["model"] == "m1" for c in stub.calls)
    assert client.current_model == "m1"


async def test_503_busy_retries_exhausted_advances_model():
    """When all busy retries are exhausted on m1, it fails over to m2."""
    settings = _settings(models=["m1", "m2"], busy_retries=2)
    client = AsyncGeminiClient(settings)

    # 3 busy errors on m1 (exceeding busy_retries=2), m2 succeeds
    stub = _StubClient(
        model_responses={
            "m1": [_make_busy_error(), _make_busy_error(), _make_busy_error()],
            "m2": ["Success on m2"],
        }
    )
    client._client = stub  # type: ignore[assignment]

    result = await client.generate("prompt")
    assert result == "Success on m2"
    # m1 was tried, then m2
    models_called = [c["model"] for c in stub.calls]
    assert "m1" in models_called
    assert "m2" in models_called
    assert client.current_model == "m2"
