"""LLM provider contract and deterministic FakeLLMProvider (Appendix B)."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class LLMError(Exception):
    """Transient provider failure (analogous to HTTP 429 or 5xx)."""


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by an LLMProvider."""

    text: str
    input_tokens: int
    output_tokens: int
    provider: str


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal provider interface that real API adapters (Claude/OpenAI/Together) implement."""

    name: str

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        """Execute a completion request for the given prompt and case note."""
        ...


class FakeLLMProvider:
    """Deterministic fake LLM provider implementing the Appendix B specification."""

    MALFORMED_RESPONSE = "Sure, here's the assessment: tier high, steps: contact caseworker"

    def __init__(
        self,
        name: str,
        failure_rate: float = 0.0,
        malformed_rate: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.name = name
        self.failure_rate = failure_rate
        self.malformed_rate = malformed_rate
        self.seed = seed
        self._rng = random.Random(seed)

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        """Simulate a provider call with latency, transient failures, and malformed outputs."""
        # 1. Simulate about 20 ms of latency.
        time.sleep(0.02)

        # 2. Draw a random number in [0, 1); raise LLMError if below failure_rate.
        if self._rng.random() < self.failure_rate:
            raise LLMError(f"{self.name}: simulated transient failure")

        # 3. Draw another random number in [0, 1); return malformed text if below malformed_rate.
        if self._rng.random() < self.malformed_rate:
            text = self.MALFORMED_RESPONSE
        else:
            # 4. Deterministic keyword-based JSON generation from lower-cased case_note.
            tier = self._classify_note(case_note)
            payload = {
                "urgency_tier": tier,
                "recommended_next_steps": [
                    "Schedule caseworker contact within 24 hours",
                    "Verify current safety and location",
                ],
                "flags": ["needs_review"] if tier in ("High", "Critical") else [],
                "confidence": 0.7,
            }
            text = json.dumps(payload)

        # 5. Token counts based on whitespace-separated words.
        input_tokens = max(20, len(prompt.split()))
        output_tokens = max(10, len(text.split()))

        # 6. Return response attributed to this provider.
        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider=self.name,
        )

    @staticmethod
    def _classify_note(case_note: str) -> str:
        note_lower = case_note.lower()
        if (
            "weapon" in note_lower
            or "immediate danger" in note_lower
            or "plan to harm" in note_lower
        ):
            return "Critical"
        if (
            "unsafe" in note_lower
            or "missing" in note_lower
            or "unsupervised" in note_lower
        ):
            return "High"
        if (
            "follow-up" in note_lower
            or "check-in" in note_lower
            or "documentation update" in note_lower
        ):
            return "Low"
        return "Medium"
