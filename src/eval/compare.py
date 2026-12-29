"""Generate per-run comparison numbers: quality, reliability, latency, token cost (§9.5).

The written final report is report/report.md, drafted from these artifacts and
report/notes-for-reports.md. This module writes only the generated run files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

from src.eval.metrics import summarize_run
from src.utils.io import load_json, read_jsonl, write_json


def load_run_predictions(run_dir: str | Path) -> list[dict[str, Any]]:
    """Load ``predictions.jsonl`` from one architecture output directory."""
    path = Path(run_dir) / "predictions.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing predictions file: {path}")
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"predictions file is empty: {path}")
    return rows


def load_run_metrics(run_dir: str | Path) -> dict[str, Any]:
    """Load ``metrics.json`` if present, otherwise summarize predictions."""
    run_path = Path(run_dir)
    metrics_path = run_path / "metrics.json"
    if metrics_path.exists():
        payload = load_json(metrics_path)
        if not isinstance(payload, dict):
            raise ValueError(f"metrics.json must be an object: {metrics_path}")
        return payload
    return summarize_run(load_run_predictions(run_path))


def compare_runs(
    single_metrics: Mapping[str, Any],
    multi_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a side-by-side summary from two architecture metric objects."""
    single_p95 = _latency_value(single_metrics, "p95")
    multi_p95 = _latency_value(multi_metrics, "p95")
    latency_ratio = None
    if single_p95 not in (None, 0) and multi_p95 is not None:
        latency_ratio = multi_p95 / single_p95

    single_tokens = _token_total(single_metrics)
    multi_tokens = _token_total(multi_metrics)
    token_ratio = None
    if single_tokens not in (None, 0) and multi_tokens is not None:
        token_ratio = multi_tokens / single_tokens

    return {
        "single": dict(single_metrics),
        "multi": dict(multi_metrics),
        "quality_winner": _higher_winner(single_metrics.get("em"), multi_metrics.get("em")),
        "f1_winner": _higher_winner(single_metrics.get("f1"), multi_metrics.get("f1")),
        "hallucination_winner": _lower_winner(
            single_metrics.get("hallucination_rate"),
            multi_metrics.get("hallucination_rate"),
        ),
        "mis_citation_winner": _lower_winner(
            single_metrics.get("mis_citation_rate"),
            multi_metrics.get("mis_citation_rate"),
        ),
        "latency_ratio_p95": latency_ratio,
        "token_ratio": token_ratio,
        "cost_ratio": _ratio(
            multi_metrics.get("estimated_cost_usd"),
            single_metrics.get("estimated_cost_usd"),
        ),
    }


def render_comparison_markdown(comparison: Mapping[str, Any]) -> str:
    """Render the generated per-run comparison tables."""
    single = comparison["single"]
    multi = comparison["multi"]
    lines = [
        "# Run comparison",
        "",
        "Generated numbers only. The written report is `report/report.md`.",
        "",
        "## Quality",
        "",
        "| Architecture | N | EM | F1 |",
        "|---|---:|---:|---:|",
        _quality_row("single", single),
        _quality_row("multi", multi),
        "",
        f"Higher EM: `{comparison['quality_winner']}`",
        "",
        "## Reliability",
        "",
        "| Architecture | Hallucination rate | Mis-citation rate |",
        "|---|---:|---:|",
        _reliability_row("single", single),
        _reliability_row("multi", multi),
        "",
        "## Delay",
        "",
        "| Architecture | Mean ms | p50 ms | p95 ms |",
        "|---|---:|---:|---:|",
        _latency_row("single", single),
        _latency_row("multi", multi),
        "",
        f"Latency ratio (multi p95 / single p95): `{_fmt(comparison['latency_ratio_p95'])}`",
        "",
        "## Cost",
        "",
        "| Architecture | Total tokens | LLM calls | USD | Cost / correct | EM / 1k tokens |",
        "|---|---:|---:|---:|---:|---:|",
        _cost_row("single", single),
        _cost_row("multi", multi),
        "",
        f"Token ratio (multi / single): `{_fmt(comparison['token_ratio'])}`",
        "",
        "## Breakdown by type",
        "",
        _breakdown_table(single, multi, "by_type"),
        "",
        "## Breakdown by level",
        "",
        _breakdown_table(single, multi, "by_level"),
        "",
    ]
    agent_breakdown = multi.get("agent_breakdown")
    if isinstance(agent_breakdown, Mapping) and agent_breakdown:
        lines.extend(
            [
                "## Multi-agent stage cost",
                "",
                "| Stage | Input tokens | Output tokens | Latency ms |",
                "|---|---:|---:|---:|",
            ]
        )
        for stage, stats in agent_breakdown.items():
            lines.append(
                "| {stage} | {input_tokens} | {output_tokens} | {latency_ms} |".format(
                    stage=stage,
                    input_tokens=_fmt(stats.get("input_tokens")),
                    output_tokens=_fmt(stats.get("output_tokens")),
                    latency_ms=_fmt(stats.get("latency_ms")),
                )
            )
        lines.append("")
    return "\n".join(lines)


def write_comparison(
    *,
    single_dir: str | Path,
    multi_dir: str | Path,
    output_md: str | Path,
) -> dict[str, Any]:
    """Write ``comparison.md`` and sibling ``comparison.json``."""
    comparison = compare_runs(load_run_metrics(single_dir), load_run_metrics(multi_dir))
    markdown_path = Path(output_md)
    json_path = markdown_path.with_name("comparison.json")
    write_json(json_path, comparison)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_comparison_markdown(comparison), encoding="utf-8")
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", required=True, help="Directory with single-agent outputs")
    parser.add_argument("--multi", required=True, help="Directory with multi-agent outputs")
    parser.add_argument(
        "--output",
        required=True,
        help="Path to comparison.md. comparison.json is written beside it.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    write_comparison(single_dir=args.single, multi_dir=args.multi, output_md=args.output)


def _quality_row(name: str, metrics: Mapping[str, Any]) -> str:
    return f"| {name} | {_fmt(metrics.get('n'), digits=0)} | {_fmt(metrics.get('em'))} | {_fmt(metrics.get('f1'))} |"


def _reliability_row(name: str, metrics: Mapping[str, Any]) -> str:
    return (
        f"| {name} | {_fmt(metrics.get('hallucination_rate'))} | "
        f"{_fmt(metrics.get('mis_citation_rate'))} |"
    )


def _latency_row(name: str, metrics: Mapping[str, Any]) -> str:
    latency = metrics.get("latency_ms") or {}
    return (
        f"| {name} | {_fmt(latency.get('mean'))} | {_fmt(latency.get('p50'))} | "
        f"{_fmt(latency.get('p95'))} |"
    )


def _cost_row(name: str, metrics: Mapping[str, Any]) -> str:
    tokens = metrics.get("tokens") or {}
    calls = metrics.get("llm_calls") or {}
    return (
        f"| {name} | {_fmt(tokens.get('total'), digits=0)} | {_fmt(calls.get('total'), digits=0)} | "
        f"{_fmt(metrics.get('estimated_cost_usd'), digits=4)} | "
        f"{_fmt(metrics.get('cost_per_correct_answer'), digits=4)} | "
        f"{_fmt(metrics.get('em_per_1k_tokens'))} |"
    )


def _breakdown_table(
    single: Mapping[str, Any],
    multi: Mapping[str, Any],
    key: str,
) -> str:
    single_groups = single.get(key) or {}
    multi_groups = multi.get(key) or {}
    names = sorted(set(single_groups) | set(multi_groups))
    lines = [
        "| Group | Single N | Single EM | Single F1 | Multi N | Multi EM | Multi F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        left = single_groups.get(name) or {}
        right = multi_groups.get(name) or {}
        lines.append(
            "| {name} | {sn} | {sem} | {sf1} | {mn} | {mem} | {mf1} |".format(
                name=name,
                sn=_fmt(left.get("n"), digits=0),
                sem=_fmt(left.get("em")),
                sf1=_fmt(left.get("f1")),
                mn=_fmt(right.get("n"), digits=0),
                mem=_fmt(right.get("em")),
                mf1=_fmt(right.get("f1")),
            )
        )
    return "\n".join(lines)


def _latency_value(metrics: Mapping[str, Any], key: str) -> float | None:
    latency = metrics.get("latency_ms")
    if not isinstance(latency, Mapping) or latency.get(key) is None:
        return None
    return float(latency[key])


def _token_total(metrics: Mapping[str, Any]) -> float | None:
    tokens = metrics.get("tokens")
    if not isinstance(tokens, Mapping) or tokens.get("total") is None:
        return None
    return float(tokens["total"])


def _higher_winner(single_value: Any, multi_value: Any) -> str:
    if single_value is None or multi_value is None:
        return "unknown"
    if float(multi_value) > float(single_value):
        return "multi"
    if float(single_value) > float(multi_value):
        return "single"
    return "tie"


def _lower_winner(single_value: Any, multi_value: Any) -> str:
    if single_value is None or multi_value is None:
        return "unknown"
    if float(multi_value) < float(single_value):
        return "multi"
    if float(single_value) < float(multi_value):
        return "single"
    return "tie"


def _ratio(numerator: Any, denominator: Any) -> float | None:
    if numerator is None or denominator in (None, 0, 0.0):
        return None
    return float(numerator) / float(denominator)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if digits == 0:
        return str(int(round(float(value))))
    return f"{float(value):.{digits}f}"


if __name__ == "__main__":
    main()
