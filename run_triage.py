"""Single-command CLI runner for the ORCA Case Triage Assistant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orca_ai import AuditTrail, CaseTriageAssistant, build_default_client
from orca_ai.eval_harness import APPENDIX_A_CASES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ORCA Case Triage Assistant on a custom note or Appendix A sample."
    )
    parser.add_argument("--case-id", default="CASE-CUSTOM", help="Case identifier")
    parser.add_argument(
        "--note",
        default=None,
        help="Free-text case intake note. If omitted, runs all 10 Appendix A notes.",
    )
    parser.add_argument(
        "--prompt-version",
        choices=["v1", "v2"],
        default="v1",
        help="Prompt version to use (default: v1)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Provider RNG seed")
    parser.add_argument(
        "--audit-log",
        type=Path,
        default=Path("logs/triage_audit.jsonl"),
        help="Path to JSONL audit log file",
    )
    args = parser.parse_args()

    client = build_default_client(primary_seed=args.seed, fallback_seed=args.seed)
    audit_trail = AuditTrail(log_path=args.audit_log)
    assistant = CaseTriageAssistant(client=client, audit_trail=audit_trail)

    if args.note is not None:
        result = assistant.triage(
            case_id=args.case_id,
            case_note=args.note,
            prompt_version=args.prompt_version,
            feature="triage",
            session_id="cli-session",
        )
        print(json.dumps(result.record.to_dict(), indent=2))
    else:
        records = []
        for case in APPENDIX_A_CASES:
            result = assistant.triage(
                case_id=case.case_id,
                case_note=case.case_note,
                prompt_version=args.prompt_version,
                feature="triage",
                session_id="cli-batch",
            )
            records.append(result.record.to_dict())
        print(json.dumps(records, indent=2))

    print("\nClient usage summary:")
    print(json.dumps(client.summary(), indent=2))
    print(f"\nAudit entries written to: {args.audit_log}")


if __name__ == "__main__":
    main()
