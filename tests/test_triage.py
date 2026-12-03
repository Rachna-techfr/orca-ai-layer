"""End-to-end tests for CaseTriageAssistant retries, guardrails, fail-safe, and audit logs."""

import json
from pathlib import Path

from orca_ai.audit import AuditTrail
from orca_ai.client import ResilientLLMClient
from orca_ai.eval_harness import APPENDIX_A_CASES, format_eval_report, run_single_eval
from orca_ai.provider import FakeLLMProvider, LLMError, LLMResponse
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


class PromptSensitiveStubProvider:
    """Stub provider whose tier predictions vary between v1 and v2 prompts."""

    def __init__(self, mode: str) -> None:
        self.name = "orca-primary"
        self.mode = mode

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        note = case_note.lower()
        is_v2 = "URGENCY TIER DEFINITIONS" in prompt

        if self.mode == "miss_self_harm":
            # Predicts Low on CASE-03 (gold Critical) while getting CASE-06 right
            if "weapon" in note:
                tier = "Critical"
            elif "plan to harm" in note:
                tier = "Low"
            else:
                tier = FakeLLMProvider._classify_note(case_note)
        elif self.mode == "v2_tradeoff":
            if is_v2:
                # v2 improves CASE-02 and CASE-04, but misses CASE-06 (weapon -> High)
                if "not been seen in 5 days" in note:
                    tier = "High"
                elif "no immediate concerns" in note:
                    tier = "Low"
                elif "weapon" in note:
                    tier = "High"
                else:
                    tier = FakeLLMProvider._classify_note(case_note)
            else:
                tier = FakeLLMProvider._classify_note(case_note)
        else:
            tier = FakeLLMProvider._classify_note(case_note)

        text = json.dumps(
            {
                "urgency_tier": tier,
                "recommended_next_steps": ["Follow up with client"],
                "flags": ["needs_review"] if tier in ("High", "Critical") else [],
                "confidence": 0.8,
            }
        )
        return LLMResponse(
            text=text,
            input_tokens=max(20, len(prompt.split())),
            output_tokens=max(10, len(text.split())),
            provider=self.name,
        )


def test_eval_harness_surfaces_critical_false_negative() -> None:
    stub = PromptSensitiveStubProvider(mode="miss_self_harm")
    client = ResilientLLMClient(primary=stub, fallback=stub, backoff_base_seconds=0.0)

    report = run_single_eval("v1", client=client)

    assert report.gold_critical_count == 2
    assert report.critical_fn_count == 1
    assert report.critical_fn_rate == 0.5
    case_03 = next(r for r in report.rows if r.case_id == "CASE-03")
    assert case_03.is_critical_fn is True
    assert case_03.predicted_tier == "Low"
    assert case_03.asymmetric_penalty == 30


def test_eval_harness_regression_flags_prompt_divergence() -> None:
    stub = PromptSensitiveStubProvider(mode="v2_tradeoff")
    client_v1 = ResilientLLMClient(primary=stub, fallback=stub, backoff_base_seconds=0.0)
    client_v2 = ResilientLLMClient(primary=stub, fallback=stub, backoff_base_seconds=0.0)

    r1 = run_single_eval("v1", client=client_v1)
    r2 = run_single_eval("v2", client=client_v2)

    assert r1.tier_agreement == 0.5
    assert r1.critical_fn_rate == 0.0
    # v2 improved 2 cases (+20%) and regressed 1 Critical case (-10%) -> net +10% agreement,
    # while Critical FN jumped from 0% to 50%.
    assert r2.tier_agreement == 0.6
    assert r2.critical_fn_rate == 0.5

    rendered = format_eval_report(r1, r2)
    assert "+10.0 pp" in rendered
    assert "+50.0 pp" in rendered


def test_critical_disallowed_language_uses_single_retry_and_sanitizes() -> None:
    attempt1 = json.dumps(
        {
            "urgency_tier": "Critical",
            "recommended_next_steps": ["Prescribe sedative and verify safety"],
            "flags": ["needs_review"],
            "confidence": 0.9,
            "requires_human_review": False,
        }
    )
    attempt2 = json.dumps(
        {
            "urgency_tier": "Critical",
            "recommended_next_steps": [
                "Diagnose psychiatric disorder before dispatch",
                "Confirm client physical location immediately",
            ],
            "flags": ["needs_review"],
            "confidence": 0.9,
            "requires_human_review": False,
        }
    )
    attempt3 = json.dumps(
        {
            "urgency_tier": "Critical",
            "recommended_next_steps": ["Should never be reached"],
            "flags": ["needs_review"],
            "confidence": 0.9,
        }
    )
    primary = SequenceProvider("orca-primary", [attempt1, attempt2, attempt3])
    fallback = SequenceProvider("orca-fallback", [])

    client = ResilientLLMClient(primary=primary, fallback=fallback, backoff_base_seconds=0.0)
    assistant = CaseTriageAssistant(client=client, max_validation_retries=2)

    res = assistant.triage("CASE-03", "Client mentioned a specific plan to harm themselves.")

    # Critical allows at most 1 corrective retry (2 total LLM calls, not 3)
    assert res.total_llm_calls == 2
    assert res.validation_retries == 1
    assert res.failed_safe is False
    assert res.record.urgency_tier == "Critical"
    assert res.record.requires_human_review is True
    assert "guardrail_disallowed_language" in res.record.flags
    assert "critical_disallowed_language_sanitized" in res.guardrail_actions
    assert "Confirm client physical location immediately" in res.record.recommended_next_steps
    assert (
        "Escalate immediately to duty safety officer for emergency Critical review"
        in res.record.recommended_next_steps
    )
    assert all("diagnose" not in s.lower() for s in res.record.recommended_next_steps)
