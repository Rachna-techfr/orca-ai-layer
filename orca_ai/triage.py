"""Case Triage Assistant orchestrating Part 1 client, Part 2 guardrails, and audit logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .audit import AuditEntry, AuditTrail
from .client import ResilientLLMClient
from .guardrails import (
    DisallowedLanguageError,
    ParsedModelOutput,
    SchemaValidationError,
    TriageRecord,
    apply_guardrails,
    build_critical_sanitized_record,
    build_fail_safe_record,
    validate_and_parse_raw_output,
)
from .prompts import build_corrective_prompt, get_prompt


@dataclass(frozen=True)
class TriageResult:
    """Full result of triaging a single case note, including telemetry and audit entry."""

    record: TriageRecord
    prompt_version: str
    provider_used: str
    used_fallback: bool
    failed_safe: bool
    retry_happened: bool
    guardrail_intervened: bool
    guardrail_actions: List[str] = field(default_factory=list)
    total_llm_calls: int = 0
    primary_attempts: int = 0
    fallback_attempts: int = 0
    validation_retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    audit_entry: Optional[AuditEntry] = None


class CaseTriageAssistant:
    """Validates, guards, retries, and audits LLM-assisted case note triage."""

    def __init__(
        self,
        client: ResilientLLMClient,
        audit_trail: Optional[AuditTrail] = None,
        max_validation_retries: int = 2,
    ) -> None:
        if max_validation_retries < 1:
            raise ValueError("max_validation_retries must be >= 1 (at least one re-prompt)")
        self.client = client
        self.audit_trail = audit_trail if audit_trail is not None else AuditTrail()
        self.max_validation_retries = max_validation_retries

    def triage(
        self,
        case_id: str,
        case_note: str,
        prompt_version: str = "v1",
        feature: str = "triage",
        session_id: Optional[str] = None,
    ) -> TriageResult:
        """Run triage on a single case note with schema-retry, guardrails, and audit trail."""
        base_prompt = get_prompt(prompt_version)
        current_prompt = base_prompt

        max_attempts = 1 + self.max_validation_retries
        raw_attempts: List[Optional[str]] = []
        guardrail_actions: List[str] = []

        total_primary_attempts = 0
        total_fallback_attempts = 0
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost_usd = 0.0
        any_fallback = False
        final_provider = "fail_safe"
        validation_retries = 0
        critical_language_retries = 0

        final_record: Optional[TriageRecord] = None
        failed_safe = False

        for attempt_idx in range(max_attempts):
            client_result = self.client.complete(
                prompt=current_prompt,
                case_note=case_note,
                feature=feature,
                session_id=session_id,
            )

            total_primary_attempts += client_result.primary_attempts
            total_fallback_attempts += client_result.fallback_attempts
            total_input_tokens += client_result.usage.input_tokens
            total_output_tokens += client_result.usage.output_tokens
            total_cost_usd += client_result.usage.cost_usd
            any_fallback = any_fallback or client_result.used_fallback
            final_provider = client_result.provider_used

            if client_result.failed_safe or client_result.response is None:
                raw_attempts.append(None)
                guardrail_actions.append("provider_fail_safe_activated")
                final_record = build_fail_safe_record(
                    case_id=case_id,
                    reason_flag="provider_fail_safe",
                    used_fallback=True,
                )
                failed_safe = True
                break

            raw_text = client_result.response.text
            raw_attempts.append(raw_text)

            parsed: Optional[ParsedModelOutput] = None
            try:
                parsed = validate_and_parse_raw_output(raw_text)
                outcome = apply_guardrails(
                    case_id=case_id,
                    parsed=parsed,
                    used_fallback=client_result.used_fallback,
                )
                guardrail_actions.extend(outcome.guardrail_actions)
                final_record = outcome.record
                break
            except SchemaValidationError as exc:
                guardrail_actions.append("schema_validation_rejected")
                if attempt_idx < max_attempts - 1:
                    validation_retries += 1
                    current_prompt = build_corrective_prompt(
                        base_prompt=base_prompt,
                        error_reason=f"schema error: {exc}",
                        previous_output=raw_text,
                    )
                    continue
                guardrail_actions.append("schema_fail_safe_activated")
                final_record = build_fail_safe_record(
                    case_id=case_id,
                    reason_flag="schema_fail_safe",
                    used_fallback=any_fallback,
                )
                failed_safe = True
                break
            except DisallowedLanguageError as exc:
                guardrail_actions.append("disallowed_language_rejected")
                is_critical = parsed is not None and parsed.urgency_tier == "Critical"
                can_retry = attempt_idx < max_attempts - 1 and (
                    not is_critical or critical_language_retries < 1
                )
                if can_retry:
                    validation_retries += 1
                    if is_critical:
                        critical_language_retries += 1
                    current_prompt = build_corrective_prompt(
                        base_prompt=base_prompt,
                        error_reason=f"disallowed clinical language: {', '.join(exc.matched_terms)}",
                        previous_output=raw_text,
                    )
                    continue
                if is_critical:
                    assert parsed is not None
                    outcome = build_critical_sanitized_record(
                        case_id=case_id,
                        parsed=parsed,
                        used_fallback=any_fallback,
                    )
                    guardrail_actions.extend(outcome.guardrail_actions)
                    final_record = outcome.record
                    break
                guardrail_actions.append("disallowed_language_fail_safe_activated")
                final_record = build_fail_safe_record(
                    case_id=case_id,
                    reason_flag="guardrail_disallowed_language",
                    used_fallback=any_fallback,
                )
                failed_safe = True
                break

        assert final_record is not None

        retry_happened = (
            validation_retries > 0
            or total_primary_attempts > len(raw_attempts)
            or total_fallback_attempts > 1
            or any_fallback
        )
        guardrail_intervened = len(guardrail_actions) > 0

        entry = AuditEntry(
            case_id=case_id,
            prompt_version=prompt_version,
            raw_model_output=raw_attempts[-1] if raw_attempts else None,
            raw_attempts=raw_attempts,
            validated_output=final_record.to_dict(),
            retry_happened=retry_happened,
            guardrail_intervened=guardrail_intervened,
            guardrail_actions=guardrail_actions,
            provider_used=final_provider,
            used_fallback=any_fallback,
            failed_safe=failed_safe,
            primary_attempts=total_primary_attempts,
            fallback_attempts=total_fallback_attempts,
            validation_retries=validation_retries,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            cost_usd=round(total_cost_usd, 8),
        )
        self.audit_trail.record(entry)

        return TriageResult(
            record=final_record,
            prompt_version=prompt_version,
            provider_used=final_provider,
            used_fallback=any_fallback,
            failed_safe=failed_safe,
            retry_happened=retry_happened,
            guardrail_intervened=guardrail_intervened,
            guardrail_actions=guardrail_actions,
            total_llm_calls=len(raw_attempts),
            primary_attempts=total_primary_attempts,
            fallback_attempts=total_fallback_attempts,
            validation_retries=validation_retries,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            cost_usd=total_cost_usd,
            audit_entry=entry,
        )
