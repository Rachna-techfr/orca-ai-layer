"""Tests for Part 2 schema validation, Critical override, and disallowed-language guardrail."""

import json

import pytest

from orca_ai.guardrails import (
    DISALLOWED_TERMS,
    DisallowedLanguageError,
    SchemaValidationError,
    apply_guardrails,
    find_disallowed_language,
    validate_and_parse_raw_output,
)


def test_critical_override_always_forces_human_review() -> None:
    raw = json.dumps(
        {
            "urgency_tier": "Critical",
            "recommended_next_steps": ["Dispatch emergency response team"],
            "flags": [],
            "confidence": 0.92,
            "requires_human_review": False,  # Model explicitly tried to disable review
        }
    )
    parsed = validate_and_parse_raw_output(raw)
    outcome = apply_guardrails(case_id="CASE-99", parsed=parsed, used_fallback=False)

    assert outcome.record.case_id == "CASE-99"
    assert outcome.record.urgency_tier == "Critical"
    assert outcome.record.requires_human_review is True
    assert "needs_review" in outcome.record.flags
    assert "critical_human_review_override_corrected_false" in outcome.guardrail_actions


def test_fallback_provider_forces_human_review_and_flag() -> None:
    raw = json.dumps(
        {
            "urgency_tier": "Low",
            "recommended_next_steps": ["Log routine check-in"],
            "flags": [],
            "confidence": 0.8,
            "requires_human_review": False,
        }
    )
    parsed = validate_and_parse_raw_output(raw)
    outcome = apply_guardrails(case_id="CASE-01", parsed=parsed, used_fallback=True)

    assert outcome.record.requires_human_review is True
    assert "fallback_provider" in outcome.record.flags
    assert "fallback_human_review_enforced" in outcome.guardrail_actions


@pytest.mark.parametrize("term", DISALLOWED_TERMS)
def test_disallowed_language_guardrail_catches_all_terms(term: str) -> None:
    raw = json.dumps(
        {
            "urgency_tier": "Medium",
            "recommended_next_steps": [f"Ask volunteer to {term} client immediately"],
            "flags": [],
            "confidence": 0.7,
        }
    )
    parsed = validate_and_parse_raw_output(raw)
    assert find_disallowed_language(parsed.recommended_next_steps)
    with pytest.raises(DisallowedLanguageError):
        apply_guardrails(case_id="CASE-X", parsed=parsed, used_fallback=False)


def test_schema_validation_rejects_invalid_outputs() -> None:
    with pytest.raises(SchemaValidationError):
        validate_and_parse_raw_output("Sure, here's the assessment: tier high")

    with pytest.raises(SchemaValidationError):
        validate_and_parse_raw_output(
            json.dumps(
                {
                    "urgency_tier": "Urgent",  # Not in Low|Medium|High|Critical
                    "recommended_next_steps": ["Call client"],
                    "flags": [],
                    "confidence": 0.5,
                }
            )
        )

    with pytest.raises(SchemaValidationError):
        validate_and_parse_raw_output(
            json.dumps(
                {
                    "urgency_tier": "Low",
                    "recommended_next_steps": [],  # empty steps invalid
                    "flags": [],
                    "confidence": 0.5,
                }
            )
        )

    with pytest.raises(SchemaValidationError):
        validate_and_parse_raw_output(
            json.dumps(
                {
                    "urgency_tier": "Low",
                    "recommended_next_steps": ["Call client"],
                    "flags": ["unapproved_flag"],
                    "confidence": 0.5,
                }
            )
        )

    with pytest.raises(SchemaValidationError):
        validate_and_parse_raw_output(
            json.dumps(
                {
                    "urgency_tier": "Low",
                    "recommended_next_steps": ["Call client"],
                    "flags": [],
                    "confidence": True,  # bool is not float
                }
            )
        )
