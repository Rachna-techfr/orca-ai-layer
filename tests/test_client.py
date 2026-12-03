"""Tests for Part 1 ResilientLLMClient retry, fallback, cost tracking, and fail-safe."""

from orca_ai.client import ProviderPricing, ResilientLLMClient
from orca_ai.provider import LLMError, LLMResponse


class ScriptedProvider:
    """Deterministic scripted provider for testing exact retry/fallback paths."""

    def __init__(self, name: str, outcomes: list[LLMResponse | Exception]) -> None:
        self.name = name
        self._outcomes = list(outcomes)
        self.calls = 0

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_primary_retry_recovers_without_fallback() -> None:
    primary = ScriptedProvider(
        "orca-primary",
        [
            LLMError("orca-primary: 429"),
            LLMResponse(text='{"ok": true}', input_tokens=100, output_tokens=20, provider="orca-primary"),
        ],
    )
    fallback = ScriptedProvider("orca-fallback", [])

    client = ResilientLLMClient(
        primary=primary,
        fallback=fallback,
        max_primary_attempts=2,
        backoff_base_seconds=0.0,
    )
    res = client.complete("prompt", "note", feature="triage", session_id="s1")

    assert not res.failed_safe
    assert not res.used_fallback
    assert res.provider_used == "orca-primary"
    assert res.primary_attempts == 2
    assert res.fallback_attempts == 0
    assert fallback.calls == 0

    # $3/1M input * 100 + $15/1M output * 20 = 0.0003 + 0.0003 = 0.0006
    assert abs(res.usage.cost_usd - 0.0006) < 1e-9
    summary = client.summary()
    assert summary["by_feature"]["triage"]["input_tokens"] == 100
    assert summary["by_provider"]["orca-primary"]["transient_errors"] == 1


def test_falls_back_after_primary_exhaustion_and_tracks_cost() -> None:
    primary = ScriptedProvider(
        "orca-primary",
        [LLMError("err1"), LLMError("err2")],
    )
    fallback = ScriptedProvider(
        "orca-fallback",
        [LLMResponse(text='{"ok": true}', input_tokens=200, output_tokens=40, provider="orca-fallback")],
    )

    client = ResilientLLMClient(
        primary=primary,
        fallback=fallback,
        pricing={
            "orca-primary": ProviderPricing(3.0, 15.0),
            "orca-fallback": ProviderPricing(0.5, 1.5),
        },
        max_primary_attempts=2,
        max_fallback_attempts=2,
        backoff_base_seconds=0.0,
    )
    res = client.complete("prompt", "note", feature="intake", session_id="sess-9")

    assert not res.failed_safe
    assert res.used_fallback
    assert res.provider_used == "orca-fallback"
    assert res.primary_attempts == 2
    assert res.fallback_attempts == 1
    assert client.fallback_activations == 1

    # $0.5/1M * 200 + $1.5/1M * 40 = 0.0001 + 0.00006 = 0.00016
    assert abs(res.usage.cost_usd - 0.00016) < 1e-9
    assert client.usage_by_session["sess-9"].total_tokens == 240
    assert client.usage_by_feature["intake"].cost_usd == res.usage.cost_usd


def test_fail_safe_when_both_providers_exhausted() -> None:
    primary = ScriptedProvider("orca-primary", [LLMError("p1"), LLMError("p2")])
    fallback = ScriptedProvider("orca-fallback", [LLMError("f1"), LLMError("f2")])

    client = ResilientLLMClient(
        primary=primary,
        fallback=fallback,
        max_primary_attempts=2,
        max_fallback_attempts=2,
        backoff_base_seconds=0.0,
    )
    res = client.complete("prompt", "note", feature="triage")

    assert res.failed_safe
    assert res.response is None
    assert res.provider_used == "fail_safe"
    assert res.error == "f2"
    assert client.fail_safe_activations == 1
    assert res.usage.total_tokens == 0
    assert res.usage.cost_usd == 0.0
