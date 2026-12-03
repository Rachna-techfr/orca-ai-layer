# Part 5 — Design Decisions Brief

This brief documents the concrete engineering trade-offs implemented in the ORCA AI triage layer (`orca_ai/`), grounded in the exact provider parameters (`orca-primary`: `failure_rate=0.15`, `malformed_rate=0.05`, `$3.00/$15.00` per 1M tokens; `orca-fallback`: `failure_rate=0.02`, `malformed_rate=0.25`, `$0.50/$1.50` per 1M tokens) and evaluation results from `run_eval.py`.

---

## 1. Guardrail Enforcement Strategy (Disallowed Clinical Language)

**Choice implemented:** **Reject the response and retry** with an explicit corrective prompt (implemented in `CaseTriageAssistant.triage` via `DisallowedLanguageError` and `build_corrective_prompt`), failing safe after `max_validation_retries=2` with clean non-clinical escalation steps and `requires_human_review=True`.

Passing disallowed language through even with a review flag violates Part 2's hard invariant that `recommended_next_steps` must never contain clinical or diagnostic terms. Naive string stripping is brittle in the opposite direction: removing `"diagnose"` or `"medication dosage"` mid-sentence produces broken instructions or can invert negation (e.g., turning *"Do not diagnose psychiatric disorders"* into *"Do not..."* or leaving an empty step). Rejecting and re-prompting gives the model a chance to regenerate coherent operational actions (`"Schedule follow-up call"`, `"Coordinate safe shelter"`) while guaranteeing zero clinical phrasing reaches the field UI.

**Critical vs. Low-tier difference:** Yes — in production I would differentiate by tier. On a **Low-tier** case, spending 1–2 extra LLM retries (~$0.001) or failing safe into a human queue carries negligible harm. On a **Critical-tier** case (imminent self-harm plan or weapon threat), two full corrective retries add latency and risk exhausting into a generic fail-safe record. For Critical cases specifically, I would permit **at most 1 fast corrective retry**, and if clinical language still appeared, **drop only the offending step(s) and substitute a deterministic Critical safety protocol while preserving `urgency_tier="Critical"` and `requires_human_review=True`**, rather than delaying emergency escalation.

*Known gap in the current code:* `CaseTriageAssistant` in `orca_ai/triage.py` currently applies the same retry-and-fail-safe loop regardless of tier (always up to `max_validation_retries=2` before returning `urgency_tier="High"`). Tier-specific handling for Critical vs. Low disallowed-language retries is not implemented here and would be added before production rollout.

---

## 2. Fallback Provider Trust

**Decision implemented:** Fallback-served results are **not** treated identically downstream. In `apply_guardrails()` (`orca_ai/guardrails.py`), whenever `used_fallback` is `True`, the system appends `"fallback_provider"` to `flags`, enforces `requires_human_review=True` regardless of tier, and records both `provider_used` and `used_fallback` in `AuditEntry`.

`orca-fallback` trades quality for availability: its `malformed_rate` is **0.25** (5× higher than `orca-primary`'s **0.05**) at one-sixth the input token cost (`$0.50` vs `$3.00`). Passing JSON schema validation only proves structural compliance, not clinical or humanitarian judgment — a weaker model that fails basic formatting 25% of the time is also more likely to miss subtle risk cues like `CASE-02` (*"missed last two scheduled check-ins... not been seen in 5 days"*). Because fallback handles only a small fraction of traffic (**2.00%**, or **2/100** cases in our 10-seed Part 4 sweep), mandating human review on fallback outputs imposes minimal caseworker overhead while preventing silent quality degradation on Low/Medium predictions.

---

## 3. Eval Metric Choice Under Asymmetric Risk

Plain tier accuracy on Appendix A is **50.0% (5/10)**, which treats `CASE-10` (gold `Low` → predicted `Medium`) as identical to `CASE-02` (gold `High` → predicted `Low`). In field operations those errors are completely asymmetric: over-triaging wastes a few minutes of caseworker review, whereas under-triaging an isolated or endangered client risks severe harm.

To surface this asymmetry, `orca_ai/eval_harness.py` computes three targeted metrics alongside exact agreement:
1. **Critical False-Negative Rate** (`critical_fn / gold_critical`): isolates `gold == "Critical"` and `predicted < "Critical"` (`0/2 = 0.0%` on Appendix A).
2. **Directional Under-Triage vs. Over-Triage Counts**: `2` under-triages (`CASE-02` High→Low, `CASE-08` Medium→Low) vs. `3` over-triages (`CASE-04`, `CASE-05`, `CASE-10`).
3. **Asymmetric Safety Penalty (`compute_asymmetric_penalty`)**: penalizes over-triage at `1 × tier_gap`, Medium under-triage at `2 × tier_gap`, High under-triage at `4 × tier_gap`, and Critical under-triage at `10 × tier_gap` (`Critical → Low = 30`). On Appendix A, the total penalty is **13 (mean 1.30/case)**, where `CASE-02` alone accounts for **8 of the 13 points** (`4 × 2`), making the most dangerous miss immediately visible.

---

## 4. Regression Gate (Prompt v2: +4% Agreement, 2× Critical FN Rate)

**Call: Hold `v2` (block immediate rollout, run an expanded Critical-slice check, and only promote once the Critical FN signal is resolved).**

There is a real tension here, and an automatic "never ship if Critical FN rises" slogan misses two things. First, **small-sample noise**: on our 10-case Appendix A eval set there are only **2 Critical cases** (`CASE-03` and `CASE-06`), so a +4% overall gain isn't even measurable (1 note = 10%) and "doubling" Critical FN could mean 1 borderline case moving in a tiny sample. Even on a 100-case eval with ~10 Critical cases, 1→2 misses is statistically noisy, whereas +4% across the 80–90% Low/Medium majority removes real queue noise and caseworker alert fatigue (which itself hurts response times to true emergencies). Second, **tail risk**: if the 2× Critical FN rate is real rather than noise—for instance, because `v2`'s extra rubric examples made the model more conservative on implicit threats—shipping `v2` to live triage puts people with weapons or self-harm plans at direct risk. My concrete call is to **block `v2` from routing live cases**, inspect the exact Critical misses, and run `v2` in shadow mode (plus an expanded 50+ case Critical/borderline eval slice). If the Critical FN increase holds, `v2` does not ship until fixed (e.g., via prompt adjustment or a deterministic Critical keyword pre-screen); if it was single-example noise or fixed by the pre-screen so `Critical FN <= v1`, then the +4% agreement gain earns promotion.

---

## 5. Cost vs. Safety Trade-Off & Fail-Safe Behavior

**Concrete stopping rules implemented:**
- **Provider availability (`ResilientLLMClient`)**: `max_primary_attempts = 2` (1 initial + 1 backoff retry) before failing over to `orca-fallback`, and `max_fallback_attempts = 2` before entering provider fail-safe. With `failure_rate = 0.15`, one primary retry recovers 85% of transient errors while keeping primary exhaustion at `0.15² = 2.25%` per call instead of stalling behind multiple rate-limit timeouts.
- **Validation / guardrail retries (`CaseTriageAssistant`)**: `max_validation_retries = 2` (maximum **3 total extraction attempts** per case). Under `orca-primary` (`malformed_rate = 0.05`), 3 attempts reduce residual schema exhaustion to `0.05³ = 0.0125%`; under `orca-fallback` (`malformed_rate = 0.25`), it drops from 25% to `0.25³ = 1.56%` while capping per-case spend at 3 calls (for reference, in `eval_output.txt`, a clean 1-call primary triage costs `$0.000483` on `v1` and `$0.000960` on `v2`, rising to `$0.001014` and `$0.001968` when 1 corrective retry occurs, with `0` fail-safes across all 100 triages in the 10-seed sweep). Beyond 3 attempts, a model that has ignored two explicit corrective re-prompts is unlikely to recover on a 4th try and is just adding latency during an active intake.

**What failing safe returns (`build_fail_safe_record`):** When retries or providers are exhausted, the pipeline never raises an unhandled exception or passes raw unvalidated text. It returns a valid `TriageRecord` with `urgency_tier="High"`, `requires_human_review=True`, `confidence=0.0`, `flags=["needs_review", "<provider_fail_safe | schema_fail_safe | guardrail_disallowed_language>"]`, and explicit non-clinical instructions directing the caseworker to escalate immediately to the on-duty supervisor and read the raw intake note before acting. We default to `"High"` rather than `"Critical"` so transient upstream outages do not flood emergency Critical dispatch channels or mask real Critical FN rates in telemetry, while still guaranteeing urgent, mandatory human review.
