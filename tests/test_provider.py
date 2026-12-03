"""Tests for Appendix B FakeLLMProvider contract."""

import json

import pytest

from orca_ai.provider import FakeLLMProvider, LLMError


def test_deterministic_with_seed() -> None:
    p1 = FakeLLMProvider("orca-primary", failure_rate=0.15, malformed_rate=0.05, seed=42)
    p2 = FakeLLMProvider("orca-primary", failure_rate=0.15, malformed_rate=0.05, seed=42)

    notes = [
        "Routine follow-up call completed.",
        "Partner has access to a weapon.",
        "Unsafe housing observed.",
        "General intake request.",
    ]
    for note in notes:
        try:
            r1 = p1.complete("prompt words here", note)
            r2 = p2.complete("prompt words here", note)
            assert r1 == r2
        except LLMError as exc1:
            with pytest.raises(LLMError) as exc2:
                p2.complete("prompt words here", note)
            assert str(exc1) == str(exc2.value)


def test_tier_keyword_precedence_and_schema() -> None:
    provider = FakeLLMProvider("test-provider", failure_rate=0.0, malformed_rate=0.0, seed=1)

    critical = json.loads(
        provider.complete("short", "Weapon and unsafe and follow-up").text
    )
    assert critical["urgency_tier"] == "Critical"
    assert critical["flags"] == ["needs_review"]
    assert critical["confidence"] == 0.7

    high = json.loads(provider.complete("short", "Minor unsupervised and follow-up").text)
    assert high["urgency_tier"] == "High"
    assert high["flags"] == ["needs_review"]

    low = json.loads(provider.complete("short", "Documentation update only").text)
    assert low["urgency_tier"] == "Low"
    assert low["flags"] == []

    medium = json.loads(provider.complete("short", "General resource inquiry").text)
    assert medium["urgency_tier"] == "Medium"
    assert medium["flags"] == []


def test_malformed_and_failure_rates_and_token_floors() -> None:
    failing = FakeLLMProvider("failer", failure_rate=1.0, malformed_rate=0.0, seed=1)
    with pytest.raises(LLMError, match="failer: simulated transient failure"):
        failing.complete("p", "note")

    malformed = FakeLLMProvider("mal", failure_rate=0.0, malformed_rate=1.0, seed=1)
    resp = malformed.complete("one two", "note")
    assert resp.text == FakeLLMProvider.MALFORMED_RESPONSE
    assert resp.input_tokens == 20  # min floor 20
    assert resp.output_tokens == 10  # 9 words -> floor 10
    assert resp.provider == "mal"

    long_prompt = " ".join(["word"] * 45)
    ok = FakeLLMProvider("ok", failure_rate=0.0, malformed_rate=0.0, seed=1)
    resp2 = ok.complete(long_prompt, "note")
    assert resp2.input_tokens == 45
    assert resp2.output_tokens >= 10
