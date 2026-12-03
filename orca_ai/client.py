"""Resilient LLM integration client with retries, fallback, and token/cost tracking."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .provider import FakeLLMProvider, LLMError, LLMProvider, LLMResponse


@dataclass(frozen=True)
class ProviderPricing:
    """Token pricing per 1 million tokens in USD."""

    input_per_million: float
    output_per_million: float

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            (input_tokens / 1_000_000.0) * self.input_per_million
            + (output_tokens / 1_000_000.0) * self.output_per_million
        )


DEFAULT_PRICING: Dict[str, ProviderPricing] = {
    "orca-primary": ProviderPricing(input_per_million=3.00, output_per_million=15.00),
    "orca-fallback": ProviderPricing(input_per_million=0.50, output_per_million=1.50),
}


@dataclass
class UsageTotals:
    """Cumulative token, cost, and reliability counters."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    transient_errors: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += cost_usd


@dataclass(frozen=True)
class CallUsage:
    """Per-call attribution record."""

    feature: str
    session_id: Optional[str]
    provider: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    primary_attempts: int
    fallback_attempts: int
    used_fallback: bool
    failed_safe: bool

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class ClientResult:
    """Result returned by ResilientLLMClient.complete()."""

    response: Optional[LLMResponse]
    provider_used: str
    used_fallback: bool
    failed_safe: bool
    primary_attempts: int
    fallback_attempts: int
    usage: CallUsage
    error: Optional[str] = None


class ResilientLLMClient:
    """Thin integration wrapper with primary retries, fallback routing, and usage accounting.

    Fail-safe contract:
        If both the primary provider (across `max_primary_attempts`) and the fallback
        provider (across `max_fallback_attempts`) fail with transient `LLMError`s,
        `complete()` does not raise an unhandled exception. Instead, it returns a
        `ClientResult` with `failed_safe=True`, `response=None`, `provider_used="fail_safe"`,
        and the final `error` string so downstream guardrails can emit a safe escalation.
    """

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider,
        pricing: Optional[Dict[str, ProviderPricing]] = None,
        max_primary_attempts: int = 2,
        max_fallback_attempts: int = 2,
        backoff_base_seconds: float = 0.05,
    ) -> None:
        if max_primary_attempts < 1:
            raise ValueError("max_primary_attempts must be >= 1")
        if max_fallback_attempts < 1:
            raise ValueError("max_fallback_attempts must be >= 1")

        self.primary = primary
        self.fallback = fallback
        self.pricing = pricing if pricing is not None else dict(DEFAULT_PRICING)
        self.max_primary_attempts = max_primary_attempts
        self.max_fallback_attempts = max_fallback_attempts
        self.backoff_base_seconds = backoff_base_seconds

        self.usage_by_feature: Dict[str, UsageTotals] = defaultdict(UsageTotals)
        self.usage_by_session: Dict[str, UsageTotals] = defaultdict(UsageTotals)
        self.usage_by_provider: Dict[str, UsageTotals] = defaultdict(UsageTotals)
        self.call_history: List[CallUsage] = []

        self.fallback_activations: int = 0
        self.fail_safe_activations: int = 0

    def complete(
        self,
        prompt: str,
        case_note: str,
        feature: str = "triage",
        session_id: Optional[str] = None,
    ) -> ClientResult:
        """Call primary provider with exponential backoff; fall back on exhaustion."""
        primary_attempts = 0
        fallback_attempts = 0
        last_error: Optional[str] = None

        response, primary_attempts, last_error = self._try_provider(
            provider=self.primary,
            prompt=prompt,
            case_note=case_note,
            max_attempts=self.max_primary_attempts,
        )

        used_fallback = False
        if response is None:
            used_fallback = True
            self.fallback_activations += 1
            response, fallback_attempts, last_error = self._try_provider(
                provider=self.fallback,
                prompt=prompt,
                case_note=case_note,
                max_attempts=self.max_fallback_attempts,
            )

        if response is None:
            self.fail_safe_activations += 1
            usage = CallUsage(
                feature=feature,
                session_id=session_id,
                provider="fail_safe",
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                primary_attempts=primary_attempts,
                fallback_attempts=fallback_attempts,
                used_fallback=True,
                failed_safe=True,
            )
            self._record_usage(usage, failed_safe=True)
            return ClientResult(
                response=None,
                provider_used="fail_safe",
                used_fallback=True,
                failed_safe=True,
                primary_attempts=primary_attempts,
                fallback_attempts=fallback_attempts,
                usage=usage,
                error=last_error,
            )

        cost = self._calculate_cost(
            response.provider, response.input_tokens, response.output_tokens
        )
        usage = CallUsage(
            feature=feature,
            session_id=session_id,
            provider=response.provider,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=cost,
            primary_attempts=primary_attempts,
            fallback_attempts=fallback_attempts,
            used_fallback=used_fallback,
            failed_safe=False,
        )
        self._record_usage(usage, failed_safe=False)
        return ClientResult(
            response=response,
            provider_used=response.provider,
            used_fallback=used_fallback,
            failed_safe=False,
            primary_attempts=primary_attempts,
            fallback_attempts=fallback_attempts,
            usage=usage,
            error=None,
        )

    def _try_provider(
        self,
        provider: LLMProvider,
        prompt: str,
        case_note: str,
        max_attempts: int,
    ) -> tuple[Optional[LLMResponse], int, Optional[str]]:
        attempts = 0
        last_error: Optional[str] = None
        for attempt in range(max_attempts):
            attempts += 1
            try:
                return provider.complete(prompt, case_note), attempts, None
            except LLMError as exc:
                last_error = str(exc)
                self.usage_by_provider[provider.name].transient_errors += 1
                if attempt < max_attempts - 1 and self.backoff_base_seconds > 0:
                    time.sleep(self.backoff_base_seconds * (2**attempt))
        return None, attempts, last_error

    def _calculate_cost(
        self, provider_name: str, input_tokens: int, output_tokens: int
    ) -> float:
        price = self.pricing.get(provider_name)
        if price is None:
            return 0.0
        return price.calculate_cost(input_tokens, output_tokens)

    def _record_usage(self, usage: CallUsage, failed_safe: bool) -> None:
        self.call_history.append(usage)
        if not failed_safe:
            self.usage_by_feature[usage.feature].add(
                usage.input_tokens, usage.output_tokens, usage.cost_usd
            )
            self.usage_by_provider[usage.provider].add(
                usage.input_tokens, usage.output_tokens, usage.cost_usd
            )
            if usage.session_id:
                self.usage_by_session[usage.session_id].add(
                    usage.input_tokens, usage.output_tokens, usage.cost_usd
                )
        else:
            self.usage_by_feature[usage.feature].calls += 1
            self.usage_by_provider["fail_safe"].calls += 1
            if usage.session_id:
                self.usage_by_session[usage.session_id].calls += 1

    def summary(self) -> dict:
        """Return cumulative token, cost, and reliability metrics across all calls."""
        total_input = sum(u.input_tokens for u in self.usage_by_provider.values())
        total_output = sum(u.output_tokens for u in self.usage_by_provider.values())
        total_cost = sum(u.cost_usd for u in self.usage_by_provider.values())
        return {
            "total_calls": len(self.call_history),
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens": total_input + total_output,
            "total_cost_usd": round(total_cost, 6),
            "fallback_activations": self.fallback_activations,
            "fail_safe_activations": self.fail_safe_activations,
            "by_provider": {
                name: {
                    "calls": totals.calls,
                    "input_tokens": totals.input_tokens,
                    "output_tokens": totals.output_tokens,
                    "cost_usd": round(totals.cost_usd, 6),
                    "transient_errors": totals.transient_errors,
                }
                for name, totals in self.usage_by_provider.items()
            },
            "by_feature": {
                name: {
                    "calls": totals.calls,
                    "input_tokens": totals.input_tokens,
                    "output_tokens": totals.output_tokens,
                    "cost_usd": round(totals.cost_usd, 6),
                }
                for name, totals in self.usage_by_feature.items()
            },
        }


def build_default_providers(
    primary_seed: int = 42,
    fallback_seed: int = 42,
) -> tuple[FakeLLMProvider, FakeLLMProvider]:
    """Instantiate Part 4's exact primary and fallback FakeLLMProvider pair."""
    primary = FakeLLMProvider(
        name="orca-primary",
        failure_rate=0.15,
        malformed_rate=0.05,
        seed=primary_seed,
    )
    fallback = FakeLLMProvider(
        name="orca-fallback",
        failure_rate=0.02,
        malformed_rate=0.25,
        seed=fallback_seed,
    )
    return primary, fallback


def build_default_client(
    primary_seed: int = 42,
    fallback_seed: int = 42,
    max_primary_attempts: int = 2,
    max_fallback_attempts: int = 2,
    backoff_base_seconds: float = 0.05,
) -> ResilientLLMClient:
    """Create a ResilientLLMClient configured with Part 4 providers and pricing."""
    primary, fallback = build_default_providers(
        primary_seed=primary_seed, fallback_seed=fallback_seed
    )
    return ResilientLLMClient(
        primary=primary,
        fallback=fallback,
        pricing=dict(DEFAULT_PRICING),
        max_primary_attempts=max_primary_attempts,
        max_fallback_attempts=max_fallback_attempts,
        backoff_base_seconds=backoff_base_seconds,
    )
