"""End-to-end tests for CaseTriageAssistant retries, guardrails, fail-safe, and audit logs."""

import json
from pathlib import Path

from orca_ai.audit import AuditTrail
from orca_ai.client import ResilientLLMClient
from orca_ai.eval_harness import APPENDIX_A_CASES, run_single_eval
from orca_ai.provider import LLMError, LLMResponse
from orca_ai.triage import CaseTriageAssistant


class SequenceProvider:
    """Test helper returning scripted responses and recording received prompts."""

    def __init__(self, name: str, responses: list[str | Exception]) -> None:
        self.name = name
        self._responses = list(responses)
        self.prompts_seen: list[str] = []

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        self.prompts_seen.append(prompt)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            text=item,
            input_tokens=max(20, len(prompt.split())),
            output_tokens=max(10, len(item.split())),
            provider=self.name,
        )


def test_schema_validation_retry_recovers_and_audits(tmp_path: Path) -> None:
    log_file = tmp_path / "audit.jsonl"
    valid_json = json.dumps(
        {
            "urgency_tier": "High",
            "recommended_next_steps": ["Conduct in-person welfare check"],
            "flags": ["needs_review"],
            "confidence": 0.85,
        }
    )
    primary = SequenceProvider(
        "orca-primary",
        [
            "Sure, here's the assessment: tier high, steps: contact caseworker",
            valid_json,
        ],
    )
    fallback = SequenceProvider("orca-fallback", [])

    client = ResilientLLMClient(primary=primary, fallback=fallback, backoff_base_seconds=0.0)
    audit = AuditTrail(log_path=log_file)
    assistant = CaseTriageAssistant(client=client, audit_trail=audit, max_validation_retries=2)

    res = assistant.triage("CASE-02", "Missed check-ins for 5 days.", prompt_version="v1")

    assert res.record.urgency_tier == "High"
    assert res.validation_retries == 1
    assert res.retry_happened is True
    assert res.guardrail_intervened is True
    assert "schema_validation_rejected" in res.guardrail_actions
    assert "CORRECTION REQUIRED" in primary.prompts_seen[1]
    assert len(audit.entries) == 1
    assert log_file.exists()
    persisted = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert persisted["case_id"] == "CASE-02"
    assert persisted["retry_happened"] is True


def test_disallowed_language_triggers_retry_and_succeeds() -> None:
    bad_json = json.dumps(
        {
            "urgency_tier": "Medium",
            "recommended_next_steps": ["Prescribe medication dosage adjustments today"],
            "flags": [],
            "confidence": 0.8,
        }
    )
    clean_json = json.dumps(
        {
            "urgency_tier": "Medium",
            "recommended_next_steps": ["Schedule follow-up call with assigned caseworker"],
            "flags": [],
            "confidence": 0.8,
        }
    )
    primary = SequenceProvider("orca-primary", [bad_json, clean_json])
    fallback = SequenceProvider("orca-fallback", [])

    client = ResilientLLMClient(primary=primary, fallback=fallback, backoff_base_seconds=0.0)
    assistant = CaseTriageAssistant(client=client, max_validation_retries=2)

    res = assistant.triage("CASE-08", "Client appeared distressed during call.")
    assert not res.failed_safe
    assert res.validation_retries == 1
    assert "disallowed_language_rejected" in res.guardrail_actions
    assert res.record.recommended_next_steps == [
        "Schedule follow-up call with assigned caseworker"
    ]


def test_disallowed_language_exhaustion_fails_safe_without_clinical_text() -> None:
    bad_json = json.dumps(
        {
            "urgency_tier": "Low",
            "recommended_next_steps": ["Diagnose psychiatric disorder on intake"],
            "flags": [],
            "confidence": 0.9,
        }
    )
    primary = SequenceProvider("orca-primary", [bad_json, bad_json, bad_json])
    fallback = SequenceProvider("orca-fallback", [])

    client = ResilientLLMClient(primary=primary, fallback=fallback, backoff_base_seconds=0.0)
    assistant = CaseTriageAssistant(client=client, max_validation_retries=2)

    res = assistant.triage("CASE-04", "General inquiry")
    assert res.failed_safe is True
    assert res.record.requires_human_review is True
    assert "guardrail_disallowed_language" in res.record.flags
    assert all(
        "diagnose" not in step.lower() and "psychiatric disorder" not in step.lower()
        for step in res.record.recommended_next_steps
    )


def test_provider_exhaustion_fails_safe_in_triage() -> None:
    primary = SequenceProvider("orca-primary", [LLMError("down"), LLMError("down")])
    fallback = SequenceProvider("orca-fallback", [LLMError("down"), LLMError("down")])
    client = ResilientLLMClient(
        primary=primary,
        fallback=fallback,
        max_primary_attempts=2,
        max_fallback_attempts=2,
        backoff_base_seconds=0.0,
    )
    assistant = CaseTriageAssistant(client=client)

    res = assistant.triage("CASE-03", "Plan to harm")
    assert res.failed_safe is True
    assert res.record.urgency_tier == "High"
    assert res.record.requires_human_review is True
    assert "provider_fail_safe" in res.record.flags
    assert res.audit_entry is not None
    assert res.audit_entry.failed_safe is True


def test_eval_harness_runs_appendix_a_reproducibly() -> None:
    r1 = run_single_eval("v1", primary_seed=42, fallback_seed=42)
    r2 = run_single_eval("v2", primary_seed=42, fallback_seed=42)

    assert r1.total_cases == len(APPENDIX_A_CASES) == 10
    assert r1.gold_critical_count == 2
    assert r1.tier_agreement == 0.5
    assert r1.critical_fn_rate == 0.0
    assert r2.total_input_tokens > r1.total_input_tokens
    assert r2.total_cost_usd > r1.total_cost_usd
