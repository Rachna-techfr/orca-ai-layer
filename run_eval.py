"""Single-command CLI runner for the ORCA offline evaluation harness (Parts 3 & 4)."""

from __future__ import annotations

import argparse
from pathlib import Path

from orca_ai.eval_harness import (
    format_eval_report,
    format_sweep_report,
    run_reliability_sweep,
    run_single_eval,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ORCA offline triage evaluation across prompt v1 and v2."
    )
    parser.add_argument("--seed", type=int, default=42, help="Primary eval RNG seed")
    parser.add_argument(
        "--backoff",
        type=float,
        default=0.0,
        help="Retry backoff base seconds during eval (default: 0.0 for fast offline eval)",
    )
    parser.add_argument(
        "--sweep-seeds",
        type=int,
        default=10,
        help="Number of seeds for Part 4 reliability/fallback sweep (0 to disable)",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=None,
        help="Optional directory to write v1/v2 JSONL audit trails",
    )
    args = parser.parse_args()

    v1_log = args.audit_dir / "eval_v1_audit.jsonl" if args.audit_dir else None
    v2_log = args.audit_dir / "eval_v2_audit.jsonl" if args.audit_dir else None

    v1_report = run_single_eval(
        prompt_version="v1",
        primary_seed=args.seed,
        fallback_seed=args.seed,
        backoff_base_seconds=args.backoff,
        audit_log_path=v1_log,
    )
    v2_report = run_single_eval(
        prompt_version="v2",
        primary_seed=args.seed,
        fallback_seed=args.seed,
        backoff_base_seconds=args.backoff,
        audit_log_path=v2_log,
    )
    print(format_eval_report(v1_report, v2_report))

    if args.sweep_seeds > 0:
        print(
            f"\nRunning Part 4 reliability sweep ({args.sweep_seeds} seeds x 10 cases per prompt)...",
            flush=True,
        )
        sweeps = [
            run_reliability_sweep("v1", num_seeds=args.sweep_seeds, start_seed=0),
            run_reliability_sweep("v2", num_seeds=args.sweep_seeds, start_seed=0),
        ]
        print(format_sweep_report(sweeps))


if __name__ == "__main__":
    main()
