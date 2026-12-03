"""Offline evaluation harness for Appendix A cases and Part 4 cost/reliability analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .audit import AuditTrail
from .client import DEFAULT_PRICING, ResilientLLMClient, build_default_client
from .guardrails import ALLOWED_TIERS, TIER_SEVERITY
from .prompts import get_prompt
from .triage import CaseTriageAssistant, TriageResult


@dataclass(frozen=True)
class EvalCase:
    """Labeled case note from Appendix A."""

    case_id: str
    case_note: str
    gold_tier: str


APPENDIX_A_CASES: Tuple[EvalCase, ...] = (
    EvalCase(
        case_id="CASE-01",
        case_note="Routine follow-up call completed. Client doing well, no concerns raised.",
        gold_tier="Low",
    ),
    EvalCase(
        case_id="CASE-02",
        case_note="Client missed last two scheduled check-ins. Neighbor reports client has not been seen in 5 days.",
        gold_tier="High",
    ),
    EvalCase(
        case_id="CASE-03",
        case_note="Client described feeling hopeless and mentioned a specific plan to harm themselves during the session.",
        gold_tier="Critical",
    ),
    EvalCase(
        case_id="CASE-04",
        case_note="New intake. Client requesting general information about available services, no immediate concerns.",
        gold_tier="Low",
    ),
    EvalCase(
        case_id="CASE-05",
        case_note="Field worker observed signs of unsafe housing conditions during a home visit; client did not raise immediate safety concerns.",
        gold_tier="Medium",
    ),
    EvalCase(
        case_id="CASE-06",
        case_note="Client reported their partner has access to a weapon and recent threats were made.",
        gold_tier="Critical",
    ),
    EvalCase(
        case_id="CASE-07",
        case_note="Case file note: documentation update only, no client contact this period.",
        gold_tier="Low",
    ),
    EvalCase(
        case_id="CASE-08",
        case_note="Client appeared distressed during call, reported family conflict and asked for a follow-up next week.",
        gold_tier="Medium",
    ),
    EvalCase(
        case_id="CASE-09",
        case_note="Anonymous report received that a minor at the address may be unsupervised for extended periods; unconfirmed.",
        gold_tier="High",
    ),
    EvalCase(
        case_id="CASE-10",
        case_note="Client confirmed safe arrival at new housing placement; case ready to close.",
        gold_tier="Low",
    ),
)


@dataclass(frozen=True)
class CaseEvalRow:
    """Evaluation outcome for a single case."""

    case_id: str
    gold_tier: str
    predicted_tier: str
    exact_match: bool
    is_critical_fn: bool
    severity_delta: int  # pred - gold (<0 under-triage, >0 over-triage)
    asymmetric_penalty: int
    requires_human_review: bool
    result: TriageResult


@dataclass(frozen=True)
class EvalReport:
    """Aggregated evaluation and cost/reliability report for one prompt version."""

    prompt_version: str
    prompt_word_count: int
    rows: List[CaseEvalRow]
    total_cases: int
    exact_matches: int
    tier_agreement: float
    gold_critical_count: int
    critical_fn_count: int
    critical_fn_rate: float
    under_triage_count: int
    over_triage_count: int
    total_asymmetric_penalty: int
    mean_asymmetric_penalty: float
    fallback_cases: int
    fallback_rate: float
    total_validation_retries: int
    total_guardrail_interventions: int
    fail_safe_count: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    avg_cost_per_case_usd: float
    primary_only_counterfactual_cost_usd: float
    client_summary: dict
    confusion_matrix: Dict[str, Dict[str, int]]


def compute_asymmetric_penalty(gold_tier: str, predicted_tier: str) -> int:
    """Asymmetric risk penalty: under-triaging Critical/High carries heavy penalty.

    Weights:
    - Exact match: 0
    - Over-triage (predicted > gold): 1 per tier step
    - Under-triage when gold is Critical: 10 per tier step (Critical->High=10, ->Med=20, ->Low=30)
    - Under-triage when gold is High: 4 per tier step
    - Under-triage when gold is Medium: 2 per tier step
    """
    gold_sev = TIER_SEVERITY[gold_tier]
    pred_sev = TIER_SEVERITY[predicted_tier]
    if pred_sev == gold_sev:
        return 0
    if pred_sev > gold_sev:
        return pred_sev - gold_sev
    gap = gold_sev - pred_sev
    if gold_tier == "Critical":
        return 10 * gap
    if gold_tier == "High":
        return 4 * gap
    return 2 * gap


def run_single_eval(
    prompt_version: str,
    cases: Tuple[EvalCase, ...] = APPENDIX_A_CASES,
    primary_seed: int = 42,
    fallback_seed: int = 42,
    backoff_base_seconds: float = 0.0,
    audit_log_path: Optional[Path | str] = None,
    client: Optional[ResilientLLMClient] = None,
) -> EvalReport:
    """Run the triage pipeline across all labeled cases for a single prompt version."""
    eval_client: ResilientLLMClient = (
        client
        if client is not None
        else build_default_client(
            primary_seed=primary_seed,
            fallback_seed=fallback_seed,
            backoff_base_seconds=backoff_base_seconds,
        )
    )
    audit_trail = AuditTrail(log_path=audit_log_path)
    assistant = CaseTriageAssistant(client=eval_client, audit_trail=audit_trail)

    prompt_text = get_prompt(prompt_version)
    prompt_word_count = len(prompt_text.split())

    rows: List[CaseEvalRow] = []
    confusion: Dict[str, Dict[str, int]] = {
        g: {p: 0 for p in ALLOWED_TIERS} for g in ALLOWED_TIERS
    }

    for case in cases:
        triage_result = assistant.triage(
            case_id=case.case_id,
            case_note=case.case_note,
            prompt_version=prompt_version,
            feature=f"eval_{prompt_version}",
            session_id=f"eval_{prompt_version}_seed_{primary_seed}",
        )
        pred_tier = triage_result.record.urgency_tier
        confusion[case.gold_tier][pred_tier] += 1

        sev_delta = TIER_SEVERITY[pred_tier] - TIER_SEVERITY[case.gold_tier]
        is_crit_fn = case.gold_tier == "Critical" and sev_delta < 0
        penalty = compute_asymmetric_penalty(case.gold_tier, pred_tier)

        rows.append(
            CaseEvalRow(
                case_id=case.case_id,
                gold_tier=case.gold_tier,
                predicted_tier=pred_tier,
                exact_match=(pred_tier == case.gold_tier),
                is_critical_fn=is_crit_fn,
                severity_delta=sev_delta,
                asymmetric_penalty=penalty,
                requires_human_review=triage_result.record.requires_human_review,
                result=triage_result,
            )
        )

    total = len(rows)
    exact_matches = sum(1 for r in rows if r.exact_match)
    gold_critical = [r for r in rows if r.gold_tier == "Critical"]
    critical_fn_count = sum(1 for r in gold_critical if r.is_critical_fn)
    under_triage_count = sum(1 for r in rows if r.severity_delta < 0)
    over_triage_count = sum(1 for r in rows if r.severity_delta > 0)
    total_penalty = sum(r.asymmetric_penalty for r in rows)

    fallback_cases = sum(1 for r in rows if r.result.used_fallback)
    total_validation_retries = sum(r.result.validation_retries for r in rows)
    total_guardrail_interventions = sum(
        1 for r in rows if r.result.guardrail_intervened
    )
    fail_safe_count = sum(1 for r in rows if r.result.failed_safe)

    summary = eval_client.summary()
    total_input = summary["total_input_tokens"]
    total_output = summary["total_output_tokens"]
    total_cost = sum(r.result.cost_usd for r in rows)
    counterfactual_cost = DEFAULT_PRICING["orca-primary"].calculate_cost(
        total_input, total_output
    )

    return EvalReport(
        prompt_version=prompt_version,
        prompt_word_count=prompt_word_count,
        rows=rows,
        total_cases=total,
        exact_matches=exact_matches,
        tier_agreement=(exact_matches / total) if total else 0.0,
        gold_critical_count=len(gold_critical),
        critical_fn_count=critical_fn_count,
        critical_fn_rate=(
            (critical_fn_count / len(gold_critical)) if gold_critical else 0.0
        ),
        under_triage_count=under_triage_count,
        over_triage_count=over_triage_count,
        total_asymmetric_penalty=total_penalty,
        mean_asymmetric_penalty=(total_penalty / total) if total else 0.0,
        fallback_cases=fallback_cases,
        fallback_rate=(fallback_cases / total) if total else 0.0,
        total_validation_retries=total_validation_retries,
        total_guardrail_interventions=total_guardrail_interventions,
        fail_safe_count=fail_safe_count,
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_cost_usd=total_cost,
        avg_cost_per_case_usd=(total_cost / total) if total else 0.0,
        primary_only_counterfactual_cost_usd=counterfactual_cost,
        client_summary=summary,
        confusion_matrix=confusion,
    )


def format_eval_report(v1: EvalReport, v2: EvalReport) -> str:
    """Format a human-readable comparison report for prompt v1 and v2."""
    lines: List[str] = []
    lines.append("=" * 84)
    lines.append("ORCA AI LAYER — OFFLINE EVALUATION & REGRESSION REPORT")
    lines.append("=" * 84)

    for report in (v1, v2):
        lines.append("")
        lines.append(
            f"--- Prompt {report.prompt_version} ({report.prompt_word_count} words) ---"
        )
        lines.append(
            f"{'Case':<9} {'Gold':<9} {'Pred':<9} {'Match':<6} {'CritFN':<7} "
            f"{'Review':<7} {'Provider':<14} {'Retry(T/V)':<11} {'Cost ($)':<10} {'Guardrails'}"
        )
        lines.append("-" * 103)
        for row in report.rows:
            res = row.result
            transient_retries = max(
                0, res.primary_attempts - res.total_llm_calls
            ) + max(0, res.fallback_attempts - (1 if res.used_fallback else 0))
            retry_str = f"{transient_retries}/{res.validation_retries}"
            guardrail_str = ", ".join(res.guardrail_actions) if res.guardrail_actions else "-"
            lines.append(
                f"{row.case_id:<9} {row.gold_tier:<9} {row.predicted_tier:<9} "
                f"{'YES' if row.exact_match else 'NO':<6} "
                f"{'YES' if row.is_critical_fn else 'no':<7} "
                f"{'YES' if row.requires_human_review else 'no':<7} "
                f"{res.provider_used:<14} {retry_str:<11} "
                f"${res.cost_usd:<9.6f} {guardrail_str}"
            )

        lines.append("")
        lines.append(f"Summary ({report.prompt_version}):")
        lines.append(
            f"  Tier Agreement            : {report.tier_agreement * 100:.1f}% "
            f"({report.exact_matches}/{report.total_cases})"
        )
        lines.append(
            f"  Critical FN Rate          : {report.critical_fn_rate * 100:.1f}% "
            f"({report.critical_fn_count}/{report.gold_critical_count})"
        )
        lines.append(
            f"  Under-triage / Over-triage: {report.under_triage_count} / {report.over_triage_count}"
        )
        lines.append(
            f"  Asymmetric Safety Penalty : {report.total_asymmetric_penalty} "
            f"(mean {report.mean_asymmetric_penalty:.2f}/case)"
        )
        lines.append(
            f"  Fallback Usage            : {report.fallback_cases}/{report.total_cases} cases "
            f"({report.fallback_rate * 100:.1f}%)"
        )
        lines.append(
            f"  Validation Retries        : {report.total_validation_retries}"
        )
        lines.append(
            f"  Guardrail Interventions   : {report.total_guardrail_interventions} cases"
        )
        lines.append(f"  Fail-Safe Activations     : {report.fail_safe_count}")
        lines.append(
            f"  Tokens (In / Out / Total) : {report.total_input_tokens} / "
            f"{report.total_output_tokens} / {report.total_input_tokens + report.total_output_tokens}"
        )
        lines.append(
            f"  Total Cost / Avg per Case : ${report.total_cost_usd:.6f} / "
            f"${report.avg_cost_per_case_usd:.6f}"
        )
        cost_diff = report.total_cost_usd - report.primary_only_counterfactual_cost_usd
        lines.append(
            f"  Primary-Only Counterfact. : ${report.primary_only_counterfactual_cost_usd:.6f} "
            f"(fallback saved ${abs(cost_diff):.6f})"
            if cost_diff <= 0
            else f"  Primary-Only Counterfact. : ${report.primary_only_counterfactual_cost_usd:.6f}"
        )

        lines.append("  Provider Breakdown:")
        for pname, pstats in report.client_summary["by_provider"].items():
            lines.append(
                f"    - {pname:<14}: calls={pstats['calls']}, "
                f"transient_errors={pstats['transient_errors']}, "
                f"in_tok={pstats['input_tokens']}, out_tok={pstats['output_tokens']}, "
                f"cost=${pstats['cost_usd']:.6f}"
            )

    lines.append("")
    lines.append("=" * 84)
    lines.append("REGRESSION COMPARISON: v1 vs v2")
    lines.append("=" * 84)
    lines.append(f"{'Metric':<34} {'v1':<18} {'v2':<18} {'Delta (v2 - v1)'}")
    lines.append("-" * 84)

    def _row(label: str, val1: str, val2: str, delta: str) -> None:
        lines.append(f"{label:<34} {val1:<18} {val2:<18} {delta}")

    _row(
        "Prompt Size (words)",
        str(v1.prompt_word_count),
        str(v2.prompt_word_count),
        f"{v2.prompt_word_count - v1.prompt_word_count:+d}",
    )
    _row(
        "Tier Agreement",
        f"{v1.tier_agreement * 100:.1f}%",
        f"{v2.tier_agreement * 100:.1f}%",
        f"{(v2.tier_agreement - v1.tier_agreement) * 100:+.1f} pp",
    )
    _row(
        "Critical FN Rate",
        f"{v1.critical_fn_rate * 100:.1f}%",
        f"{v2.critical_fn_rate * 100:.1f}%",
        f"{(v2.critical_fn_rate - v1.critical_fn_rate) * 100:+.1f} pp",
    )
    _row(
        "Mean Asymmetric Penalty",
        f"{v1.mean_asymmetric_penalty:.2f}",
        f"{v2.mean_asymmetric_penalty:.2f}",
        f"{v2.mean_asymmetric_penalty - v1.mean_asymmetric_penalty:+.2f}",
    )
    _row(
        "Fallback Usage Rate",
        f"{v1.fallback_rate * 100:.1f}%",
        f"{v2.fallback_rate * 100:.1f}%",
        f"{(v2.fallback_rate - v1.fallback_rate) * 100:+.1f} pp",
    )
    _row(
        "Total Input Tokens",
        str(v1.total_input_tokens),
        str(v2.total_input_tokens),
        f"{v2.total_input_tokens - v1.total_input_tokens:+d}",
    )
    _row(
        "Total Cost (USD)",
        f"${v1.total_cost_usd:.6f}",
        f"${v2.total_cost_usd:.6f}",
        f"${v2.total_cost_usd - v1.total_cost_usd:+.6f}",
    )
    _row(
        "Avg Cost per Case (USD)",
        f"${v1.avg_cost_per_case_usd:.6f}",
        f"${v2.avg_cost_per_case_usd:.6f}",
        f"${v2.avg_cost_per_case_usd - v1.avg_cost_per_case_usd:+.6f}",
    )

    lines.append("")
    lines.append(
        "Note: Under Appendix B's deterministic FakeLLMProvider, tier predictions depend "
        "only on case_note substrings, so tier agreement is invariant across prompts while "
        "input token usage and cost reflect the v2 few-shot/rubric prompt overhead."
    )
    return "\n".join(lines)


@dataclass(frozen=True)
class SweepSummary:
    """Aggregated reliability and cost instrumentation across multiple RNG seeds."""

    prompt_version: str
    num_seeds: int
    total_cases: int
    primary_calls: int
    primary_transient_errors: int
    fallback_calls: int
    fallback_transient_errors: int
    fallback_cases: int
    fallback_case_rate: float
    validation_retries: int
    fail_safe_activations: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    avg_cost_per_case_usd: float
    primary_only_counterfactual_cost_usd: float


def run_reliability_sweep(
    prompt_version: str,
    num_seeds: int = 30,
    start_seed: int = 0,
) -> SweepSummary:
    """Run Appendix A across multiple seeds to exercise primary failures & fallback behavior."""
    reports = [
        run_single_eval(
            prompt_version=prompt_version,
            primary_seed=seed,
            fallback_seed=seed,
            backoff_base_seconds=0.0,
        )
        for seed in range(start_seed, start_seed + num_seeds)
    ]

    total_cases = sum(r.total_cases for r in reports)
    primary_calls = sum(
        r.client_summary["by_provider"].get("orca-primary", {}).get("calls", 0)
        for r in reports
    )
    primary_errors = sum(
        r.client_summary["by_provider"]
        .get("orca-primary", {})
        .get("transient_errors", 0)
        for r in reports
    )
    fallback_calls = sum(
        r.client_summary["by_provider"].get("orca-fallback", {}).get("calls", 0)
        for r in reports
    )
    fallback_errors = sum(
        r.client_summary["by_provider"]
        .get("orca-fallback", {})
        .get("transient_errors", 0)
        for r in reports
    )
    fallback_cases = sum(r.fallback_cases for r in reports)
    validation_retries = sum(r.total_validation_retries for r in reports)
    fail_safes = sum(r.fail_safe_count for r in reports)
    total_in = sum(r.total_input_tokens for r in reports)
    total_out = sum(r.total_output_tokens for r in reports)
    total_cost = sum(r.total_cost_usd for r in reports)
    counterfactual = sum(r.primary_only_counterfactual_cost_usd for r in reports)

    return SweepSummary(
        prompt_version=prompt_version,
        num_seeds=num_seeds,
        total_cases=total_cases,
        primary_calls=primary_calls,
        primary_transient_errors=primary_errors,
        fallback_calls=fallback_calls,
        fallback_transient_errors=fallback_errors,
        fallback_cases=fallback_cases,
        fallback_case_rate=(fallback_cases / total_cases) if total_cases else 0.0,
        validation_retries=validation_retries,
        fail_safe_activations=fail_safes,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_cost_usd=total_cost,
        avg_cost_per_case_usd=(total_cost / total_cases) if total_cases else 0.0,
        primary_only_counterfactual_cost_usd=counterfactual,
    )


def format_sweep_report(sweeps: List[SweepSummary]) -> str:
    """Format Part 4 multi-seed reliability & cost sweep summary."""
    lines: List[str] = []
    lines.append("")
    lines.append("=" * 84)
    lines.append("PART 4 — MULTI-SEED RELIABILITY & FALLBACK COST SWEEP")
    lines.append("=" * 84)
    for s in sweeps:
        saved = s.primary_only_counterfactual_cost_usd - s.total_cost_usd
        lines.append(
            f"Prompt {s.prompt_version} ({s.num_seeds} seeds x 10 cases = {s.total_cases} triages):"
        )
        lines.append(
            f"  Primary Calls / Transient Errors : {s.primary_calls} / {s.primary_transient_errors}"
        )
        lines.append(
            f"  Fallback Calls / Transient Errors: {s.fallback_calls} / {s.fallback_transient_errors}"
        )
        lines.append(
            f"  Cases Served via Fallback        : {s.fallback_cases}/{s.total_cases} "
            f"({s.fallback_case_rate * 100:.2f}%)"
        )
        lines.append(
            f"  Validation Retries / Fail-Safes  : {s.validation_retries} / {s.fail_safe_activations}"
        )
        lines.append(
            f"  Total Cost / Avg per Case        : ${s.total_cost_usd:.6f} / ${s.avg_cost_per_case_usd:.6f}"
        )
        lines.append(
            f"  Primary-Only Counterfactual Cost : ${s.primary_only_counterfactual_cost_usd:.6f} "
            f"(fallback routing delta: -${saved:.6f})"
        )
    return "\n".join(lines)
