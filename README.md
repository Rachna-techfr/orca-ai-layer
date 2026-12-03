# ORCA AI Layer — Case Triage Integration, Guardrails & Eval Harness

A dependency-free Python 3.10+ implementation of the ORCA AI triage layer for Solace Relief Network (SRN), built around the deterministic `FakeLLMProvider` contract (Appendix B).

## Project Structure

```text
orca-ai-layer/
├── orca_ai/
│   ├── __init__.py        # Public exports
│   ├── provider.py        # LLMProvider protocol, LLMError, LLMResponse, FakeLLMProvider (Appendix B)
│   ├── client.py          # ResilientLLMClient: retries, backoff, fallback routing, token/cost tracking
│   ├── prompts.py         # Versioned triage prompts (v1 concise zero-shot, v2 rubric + few-shot) & corrective re-prompt
│   ├── guardrails.py      # Strict JSON schema validation, Critical override, disallowed-language check, fail-safe record
│   ├── audit.py           # Structured AuditEntry & JSONL AuditTrail logger
│   ├── triage.py          # CaseTriageAssistant orchestrating client, validation retries, guardrails, and audit
│   └── eval_harness.py    # Appendix A dataset, asymmetric metrics, v1 vs v2 comparison, Part 4 multi-seed sweep
├── tests/
│   ├── test_provider.py   # Determinism, tier keyword precedence, failure/malformed rates
│   ├── test_client.py     # Retry recovery, fallback switch, feature/session cost tracking, fail-safe
│   ├── test_guardrails.py # Critical review override, fallback review policy, disallowed terms, schema checks
│   └── test_triage.py     # End-to-end validation retry, disallowed-language retry/fail-safe, audit log, eval
├── run_triage.py          # Single-command CLI to triage a custom note or all 10 Appendix A notes
├── run_eval.py            # Single-command CLI for Part 3 & Part 4 evaluation + regression report
├── eval_output.txt        # Captured output from `python run_eval.py`
├── DESIGN_DECISIONS.md    # Part 5 Design Decisions Brief
└── README.md
```

## Provider Configuration (Part 4)

Configured via `build_default_providers()` and `DEFAULT_PRICING` in [orca_ai/client.py](orca_ai/client.py):

| Provider | `failure_rate` | `malformed_rate` | Input Cost ($ / 1M tok) | Output Cost ($ / 1M tok) |
|---|---:|---:|---:|---:|
| `orca-primary` | `0.15` | `0.05` | `$3.00` | `$15.00` |
| `orca-fallback` | `0.02` | `0.25` | `$0.50` | `$1.50` |

## Key Design Assumptions

- **Retry & Fallback Budget**: `ResilientLLMClient` makes up to `max_primary_attempts=2` (1 initial + 1 exponential-backoff retry) before routing to `orca-fallback` (up to `max_fallback_attempts=2`). `CaseTriageAssistant` allows up to `max_validation_retries=2` (3 total extraction attempts) on malformed JSON or disallowed clinical language before returning a fail-safe record.
- **Schema Compatibility with Appendix B**: `FakeLLMProvider` does not emit `case_id` or `requires_human_review`. The validator requires `urgency_tier`, `recommended_next_steps`, `flags`, and `confidence` from the model, injects `case_id` from the input, and accepts `requires_human_review` as optional (defaulting to `True` for `High`/`Critical` or flagged outputs, and always overridden to `True` for `Critical`).
- **Fallback Trust Policy**: Results served via `orca-fallback` receive the `"fallback_provider"` flag and have `requires_human_review` forced to `True`.
- **Fail-Safe Output**: Exhausting providers or validation retries returns `urgency_tier="High"`, `confidence=0.0`, `requires_human_review=True`, an explicit fail-safe flag (`provider_fail_safe`, `schema_fail_safe`, or `guardrail_disallowed_language`), and non-clinical manual escalation instructions.

## How to Run

### 1. Run the Offline Evaluation Harness (Parts 3 & 4)

```bash
python run_eval.py
```

Options:
- `--seed 42`: RNG seed for the primary 10-case `v1` vs `v2` comparison (default: `42`)
- `--sweep-seeds 10`: Number of seeds for the Part 4 multi-seed reliability/fallback cost sweep (default: `10`; pass `0` to skip)
- `--audit-dir logs/eval`: Optional directory to write `eval_v1_audit.jsonl` and `eval_v2_audit.jsonl`

### 2. Run the Triage Pipeline

Triage a single case note:

```bash
python run_triage.py --case-id CASE-101 --note "Client reported partner has access to a weapon and recent threats were made." --prompt-version v2
```

Triage all 10 Appendix A sample notes:

```bash
python run_triage.py
```

Audit entries are appended to `logs/triage_audit.jsonl` by default.

### 3. Run the Test Suite

```bash
python -m pytest -v
```
