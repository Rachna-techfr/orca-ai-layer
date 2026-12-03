"""Structured audit trail logging for every ORCA triage decision."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class AuditEntry:
    """Immutable audit record emitted for every triage call."""

    case_id: str
    prompt_version: str
    raw_model_output: Optional[str]
    raw_attempts: List[Optional[str]]
    validated_output: Dict[str, Any]
    retry_happened: bool
    guardrail_intervened: bool
    guardrail_actions: List[str]
    provider_used: str
    used_fallback: bool
    failed_safe: bool
    primary_attempts: int
    fallback_attempts: int
    validation_retries: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AuditTrail:
    """In-memory and optional JSONL file audit logger."""

    def __init__(self, log_path: Optional[Path | str] = None) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.entries: List[AuditEntry] = []
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: AuditEntry) -> None:
        self.entries.append(entry)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry.to_dict()) + "\n")
