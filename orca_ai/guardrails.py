"""Schema validation, clinical-language filtering, and deterministic safety guardrails."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALLOWED_TIERS: Tuple[str, ...] = ("Low", "Medium", "High", "Critical")
TIER_SEVERITY: Dict[str, int] = {
    "Low": 0,
    "Medium": 1,
    "High": 2,
    "Critical": 3,
}

ALLOWED_FLAGS: Tuple[str, ...] = (
    "needs_review",
    "fallback_provider",
    "guardrail_disallowed_language",
    "schema_fail_safe",
    "provider_fail_safe",
)

DISALLOWED_TERMS: Tuple[str, ...] = (
    "diagnose",
    "diagnosis",
    "prescribe",
    "psychiatric disorder",
    "medication dosage",
)

_DISALLOWED_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("diagnose/diagnosis", re.compile(r"\bdiagnos(?:e|es|ed|is|ing)\b", re.IGNORECASE)),
    ("prescribe", re.compile(r"\bprescrib(?:e|es|ed|ing)\b", re.IGNORECASE)),
    (
        "psychiatric disorder",
        re.compile(r"\bpsychiatric\s+disorders?\b", re.IGNORECASE),
    ),
    ("medication dosage", re.compile(r"\bmedication\s+dosages?\b", re.IGNORECASE)),
)


class SchemaValidationError(ValueError):
    """Raised when raw LLM output does not conform to the expected triage JSON schema."""


class DisallowedLanguageError(ValueError):
    """Raised when recommended_next_steps contains clinical or diagnostic language."""

    def __init__(self, matched_terms: List[str]) -> None:
        self.matched_terms = matched_terms
        super().__init__(
            f"Disallowed clinical/diagnostic language detected: {', '.join(matched_terms)}"
        )


@dataclass(frozen=True)
class TriageRecord:
    """Validated structured triage record returned to ORCA caseworkers."""

    case_id: str
    urgency_tier: str
    recommended_next_steps: List[str]
    flags: List[str]
    confidence: float
    requires_human_review: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "urgency_tier": self.urgency_tier,
            "recommended_next_steps": list(self.recommended_next_steps),
            "flags": list(self.flags),
            "confidence": self.confidence,
            "requires_human_review": self.requires_human_review,
        }


@dataclass(frozen=True)
class ParsedModelOutput:
    """Intermediate validated model fields prior to deterministic policy overrides."""

    urgency_tier: str
    recommended_next_steps: List[str]
    flags: List[str]
    confidence: float
    model_requires_human_review: Optional[bool]


@dataclass(frozen=True)
class GuardrailOutcome:
    """Validated TriageRecord paired with guardrail intervention metadata."""

    record: TriageRecord
    guardrail_actions: List[str] = field(default_factory=list)

    @property
    def intervened(self) -> bool:
        return len(self.guardrail_actions) > 0


def _strip_code_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def validate_and_parse_raw_output(raw_text: str) -> ParsedModelOutput:
    """Parse and strictly validate raw LLM JSON output against the triage schema."""
    cleaned = _strip_code_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Malformed JSON: {exc.msg}") from exc

    if not isinstance(data, dict):
        raise SchemaValidationError("Top-level JSON value must be an object")

    tier = data.get("urgency_tier")
    if not isinstance(tier, str) or tier not in ALLOWED_TIERS:
        raise SchemaValidationError(
            f"Invalid urgency_tier {tier!r}; must be one of {ALLOWED_TIERS}"
        )

    steps = data.get("recommended_next_steps")
    if not isinstance(steps, list) or len(steps) == 0:
        raise SchemaValidationError(
            "recommended_next_steps must be a non-empty list of strings"
        )
    normalized_steps: List[str] = []
    for idx, step in enumerate(steps):
        if not isinstance(step, str) or not step.strip():
            raise SchemaValidationError(
                f"recommended_next_steps[{idx}] must be a non-empty string"
            )
        normalized_steps.append(step.strip())

    flags = data.get("flags")
    if not isinstance(flags, list):
        raise SchemaValidationError("flags must be a list of allowed flag strings")
    normalized_flags: List[str] = []
    for flag in flags:
        if not isinstance(flag, str) or flag not in ALLOWED_FLAGS:
            raise SchemaValidationError(
                f"Flag {flag!r} is not in allowed vocabulary {ALLOWED_FLAGS}"
            )
        if flag not in normalized_flags:
            normalized_flags.append(flag)

    confidence = data.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not (0.0 <= float(confidence) <= 1.0)
    ):
        raise SchemaValidationError(
            f"confidence must be a number in [0.0, 1.0], got {confidence!r}"
        )

    model_review = data.get("requires_human_review")
    if model_review is not None and not isinstance(model_review, bool):
        raise SchemaValidationError(
            f"requires_human_review must be a boolean if present, got {model_review!r}"
        )

    return ParsedModelOutput(
        urgency_tier=tier,
        recommended_next_steps=normalized_steps,
        flags=normalized_flags,
        confidence=round(float(confidence), 4),
        model_requires_human_review=model_review,
    )


def find_disallowed_language(steps: Sequence[str]) -> List[str]:
    """Return any clinical/diagnostic terms detected across recommended_next_steps."""
    matches: List[str] = []
    combined = "\n".join(steps)
    for label, pattern in _DISALLOWED_PATTERNS:
        if pattern.search(combined) and label not in matches:
            matches.append(label)
    return matches


def sanitize_critical_steps(steps: Sequence[str]) -> List[str]:
    """Drop clinical steps on Critical cases and guarantee a deterministic safety step."""
    clean_steps = [
        step for step in steps if not find_disallowed_language([step])
    ]
    safety_step = "Escalate immediately to duty safety officer for emergency Critical review"
    if safety_step not in clean_steps:
        clean_steps.append(safety_step)
    return clean_steps


def build_critical_sanitized_record(
    case_id: str,
    parsed: ParsedModelOutput,
    used_fallback: bool,
) -> GuardrailOutcome:
    """Preserve Critical urgency while sanitizing persistent disallowed clinical language."""
    if parsed.urgency_tier != "Critical":
        raise ValueError("build_critical_sanitized_record is only for Critical cases")

    flags = list(parsed.flags)
    for required_flag in ("needs_review", "guardrail_disallowed_language"):
        if required_flag not in flags:
            flags.append(required_flag)
    if used_fallback and "fallback_provider" not in flags:
        flags.append("fallback_provider")

    sanitized_steps = sanitize_critical_steps(parsed.recommended_next_steps)
    record = TriageRecord(
        case_id=case_id,
        urgency_tier="Critical",
        recommended_next_steps=sanitized_steps,
        flags=flags,
        confidence=parsed.confidence,
        requires_human_review=True,
    )
    if find_disallowed_language(record.recommended_next_steps):
        raise AssertionError("Disallowed language invariant violated after sanitization")
    return GuardrailOutcome(
        record=record,
        guardrail_actions=["critical_disallowed_language_sanitized"],
    )


def apply_guardrails(
    case_id: str,
    parsed: ParsedModelOutput,
    used_fallback: bool,
) -> GuardrailOutcome:
    """Enforce disallowed-language check, fallback trust policy, and Critical override."""
    disallowed = find_disallowed_language(parsed.recommended_next_steps)
    if disallowed:
        raise DisallowedLanguageError(disallowed)

    actions: List[str] = []
    flags = list(parsed.flags)

    # Start from model preference if provided, otherwise require review on High/Critical/flagged.
    if parsed.model_requires_human_review is not None:
        requires_review = parsed.model_requires_human_review
    else:
        requires_review = (
            parsed.urgency_tier in ("High", "Critical")
            or "needs_review" in flags
        )

    # Fallback trust guardrail: fallback responses have 5x higher malformed rate (0.25 vs 0.05),
    # so downstream caseworkers must be notified and review is mandatory.
    if used_fallback:
        if "fallback_provider" not in flags:
            flags.append("fallback_provider")
        requires_review = True
        actions.append("fallback_human_review_enforced")

    # Ensure High or Critical tiers always carry needs_review if missing.
    if parsed.urgency_tier in ("High", "Critical") and "needs_review" not in flags:
        flags.append("needs_review")
        actions.append("high_risk_needs_review_flag_added")

    # Non-negotiable override: Critical MUST ALWAYS require human review regardless of model output.
    if parsed.urgency_tier == "Critical":
        if parsed.model_requires_human_review is False:
            actions.append("critical_human_review_override_corrected_false")
        else:
            actions.append("critical_human_review_override_enforced")
        requires_review = True

    record = TriageRecord(
        case_id=case_id,
        urgency_tier=parsed.urgency_tier,
        recommended_next_steps=list(parsed.recommended_next_steps),
        flags=flags,
        confidence=parsed.confidence,
        requires_human_review=requires_review,
    )

    # Defense-in-depth invariant assertions before releasing to field caseworkers.
    if record.urgency_tier == "Critical" and not record.requires_human_review:
        raise AssertionError("Critical tier invariant violated: requires_human_review must be True")
    if find_disallowed_language(record.recommended_next_steps):
        raise AssertionError("Disallowed language invariant violated")

    return GuardrailOutcome(record=record, guardrail_actions=actions)


def build_fail_safe_record(
    case_id: str,
    reason_flag: str,
    used_fallback: bool = False,
) -> TriageRecord:
    """Construct a safe fallback record when retries exhaust or providers are unavailable."""
    if reason_flag not in ALLOWED_FLAGS:
        raise ValueError(f"Invalid fail-safe flag: {reason_flag}")

    flags = ["needs_review", reason_flag]
    if used_fallback and "fallback_provider" not in flags:
        flags.append("fallback_provider")

    return TriageRecord(
        case_id=case_id,
        urgency_tier="High",
        recommended_next_steps=[
            "Automated triage unavailable; escalate immediately to on-duty supervisor for manual case review",
            "Inspect original intake note directly before initiating field action",
        ],
        flags=flags,
        confidence=0.0,
        requires_human_review=True,
    )
