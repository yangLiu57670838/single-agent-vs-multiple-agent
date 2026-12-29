"""Write structured JSONL traces per workflow step (§8.2, §9.3)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from src.utils.io import append_jsonl, write_jsonl


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 form."""
    return datetime.now(timezone.utc).isoformat()


class TraceLogger:
    """Append one JSON object per experiment or workflow event."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.events: list[dict[str, Any]] = []

    def log(
        self,
        *,
        event: str,
        architecture: str | None = None,
        example_id: str | None = None,
        stage: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Record one event and append it to the trace file."""
        row: dict[str, Any] = {
            "timestamp": utc_now_iso(),
            "event": event,
            "architecture": architecture,
            "example_id": example_id,
            "stage": stage,
        }
        row.update(fields)
        self.events.append(row)
        append_jsonl(self.path, row)
        return row

    def log_llm_call(
        self,
        *,
        architecture: str,
        example_id: str,
        stage: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        estimated_cost_usd: float,
        completion: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Record one completed LLM call, including raw completion text."""
        return self.log(
            event="llm_call",
            architecture=architecture,
            example_id=example_id,
            stage=stage,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            completion=completion,
            **fields,
        )

    def log_handoff(
        self,
        *,
        example_id: str,
        source: str,
        target: str,
        attempt: int,
        issue_code: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Record the verifier-to-reasoner retry handoff (§7.2.8)."""
        return self.log(
            event="handoff",
            architecture="multi",
            example_id=example_id,
            stage="handoff",
            source=source,
            target=target,
            attempt=attempt,
            issue_code=issue_code,
            **fields,
        )

    def rewrite(self, rows: list[Mapping[str, Any]] | None = None) -> None:
        """Replace the trace file with the in-memory events or ``rows``."""
        write_jsonl(self.path, self.events if rows is None else rows)
