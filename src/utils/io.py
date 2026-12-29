"""Shared helpers: load YAML configs, read/write JSONL, compute latency percentiles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT_CONFIG = REPO_ROOT / "configs" / "experiment.yaml"
DEFAULT_MULTI_AGENT_CONFIG = REPO_ROOT / "configs" / "multi_agent.yaml"
DEFAULT_PRICING_CONFIG = REPO_ROOT / "configs" / "pricing.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return a dict."""
    file_path = Path(path)
    with file_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {file_path}")
    return data


def load_json(path: str | Path) -> Any:
    """Load a JSON file."""
    file_path = Path(path)
    with file_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> None:
    """Write a JSON file, creating parent directories if needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_experiment_config(path: str | Path = DEFAULT_EXPERIMENT_CONFIG) -> dict[str, Any]:
    """Load shared experiment settings."""
    return load_yaml(path)


def load_multi_agent_config(path: str | Path = DEFAULT_MULTI_AGENT_CONFIG) -> dict[str, Any]:
    """Load multi-agent caps such as top_k and max_rounds."""
    return load_yaml(path)


def load_pricing(path: str | Path = DEFAULT_PRICING_CONFIG) -> dict[str, Any]:
    """Load per-model token prices."""
    return load_yaml(path)


def load_subset_ids(path: str | Path) -> list[str]:
    """Load saved subset IDs from a JSON file with an ``ids`` list."""
    payload = load_json(path)
    if not isinstance(payload, dict) or "ids" not in payload:
        raise ValueError(f"subset file must contain an ids list: {path}")
    ids = payload["ids"]
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"subset ids must be a non-empty list: {path}")
    return [str(example_id) for example_id in ids]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of objects."""
    file_path = Path(path)
    rows: list[dict[str, Any]] = []
    with file_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row {line_number} must be an object: {file_path}")
            rows.append(row)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write objects as JSONL, replacing the file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, row: Mapping[str, Any]) -> None:
    """Append one object to a JSONL file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def latency_percentiles(values_ms: Iterable[float]) -> dict[str, float]:
    """Return mean, p50, p95, and p99 for latency values in milliseconds."""
    values = sorted(float(value) for value in values_ms)
    if not values:
        raise ValueError("latency_percentiles needs at least one value")

    def percentile(pct: float) -> float:
        if len(values) == 1:
            return values[0]
        rank = (len(values) - 1) * pct
        low = int(rank)
        high = min(low + 1, len(values) - 1)
        weight = rank - low
        return values[low] * (1.0 - weight) + values[high] * weight

    return {
        "mean": sum(values) / len(values),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
    }
