"""ORCA AI Layer: resilient LLM integration, guardrails, triage assistant, and eval harness."""

from .audit import AuditEntry, AuditTrail
from .client import (
    DEFAULT_PRICING,
    CallUsage,
    ClientResult,
    ProviderPricing,
    ResilientLLMClient,
    UsageTotals,
    build_default_client,
    build_default_providers,
)
from .guardrails import (
    ALLOWED_FLAGS,
    ALLOWED_TIERS,
    DISALLOWED_TERMS,
    DisallowedLanguageError,
    GuardrailOutcome,
    SchemaValidationError,
    TriageRecord,
)
from .prompts import PROMPT_V1, PROMPT_V2, PROMPT_VERSIONS
from .provider import FakeLLMProvider, LLMError, LLMProvider, LLMResponse
from .triage import CaseTriageAssistant, TriageResult

__all__ = [
    "ALLOWED_FLAGS",
    "ALLOWED_TIERS",
    "AuditEntry",
    "AuditTrail",
    "CallUsage",
    "CaseTriageAssistant",
    "ClientResult",
    "DEFAULT_PRICING",
    "DISALLOWED_TERMS",
    "DisallowedLanguageError",
    "FakeLLMProvider",
    "GuardrailOutcome",
    "LLMError",
    "LLMProvider",
    "LLMResponse",
    "PROMPT_V1",
    "PROMPT_V2",
    "PROMPT_VERSIONS",
    "ProviderPricing",
    "ResilientLLMClient",
    "SchemaValidationError",
    "TriageRecord",
    "TriageResult",
    "UsageTotals",
    "build_default_client",
    "build_default_providers",
]
