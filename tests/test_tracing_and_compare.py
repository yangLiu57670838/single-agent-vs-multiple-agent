"""Tests for trace logging and comparison file generation."""

from pathlib import Path

from src.eval.compare import write_comparison
from src.utils.io import read_jsonl, write_json, write_jsonl
from src.utils.tracing import TraceLogger


def test_trace_logger_appends_llm_and_handoff_events(tmp_path: Path) -> None:
    logger = TraceLogger(tmp_path / "traces.jsonl")
    logger.log(event="experiment_start", architecture="multi")
    logger.log_llm_call(
        architecture="multi",
        example_id="ex1",
        stage="retriever",
        input_tokens=10,
        output_tokens=4,
        latency_ms=12.5,
        estimated_cost_usd=0.0001,
        completion='{"top_k_indices": [0, 2]}',
    )
    logger.log_handoff(
        example_id="ex1",
        source="verifier",
        target="reasoner",
        attempt=2,
        issue_code="unsupported_claim",
    )
    rows = read_jsonl(tmp_path / "traces.jsonl")
    assert [row["event"] for row in rows] == ["experiment_start", "llm_call", "handoff"]
    assert rows[2]["issue_code"] == "unsupported_claim"


def test_write_comparison_creates_json_and_markdown(tmp_path: Path) -> None:
    single_dir = tmp_path / "single"
    multi_dir = tmp_path / "multi"
    single_dir.mkdir()
    multi_dir.mkdir()
    write_jsonl(
        single_dir / "predictions.jsonl",
        [
            {
                "id": "ex1",
                "em": 1,
                "f1": 1.0,
                "type": "comparison",
                "level": "easy",
                "latency_ms": 1000,
                "input_tokens": 100,
                "output_tokens": 10,
                "llm_calls": 1,
                "estimated_cost_usd": 0.001,
                "architecture": "single",
                "hallucination": 0,
            }
        ],
    )
    write_json(
        multi_dir / "metrics.json",
        {
            "n": 1,
            "architecture": "multi",
            "em": 0.0,
            "f1": 0.0,
            "by_type": {"comparison": {"n": 1, "em": 0.0, "f1": 0.0}},
            "by_level": {"easy": {"n": 1, "em": 0.0, "f1": 0.0}},
            "latency_ms": {"mean": 2500, "p50": 2500, "p95": 2500, "p99": 2500},
            "tokens": {"input": 200, "output": 20, "total": 220, "mean_total": 220},
            "llm_calls": {"total": 3, "mean": 3},
            "estimated_cost_usd": 0.003,
            "cost_per_correct_answer": None,
            "em_per_1k_tokens": 0.0,
            "hallucination_rate": 0.0,
            "mis_citation_rate": 0.0,
            "agent_breakdown": {
                "retriever": {
                    "input_tokens": 80,
                    "output_tokens": 8,
                    "latency_ms": 700,
                }
            },
        },
    )
    output_md = tmp_path / "comparison.md"
    comparison = write_comparison(
        single_dir=single_dir,
        multi_dir=multi_dir,
        output_md=output_md,
    )
    assert comparison["quality_winner"] == "single"
    assert comparison["latency_ratio_p95"] == 2.5
    assert (tmp_path / "comparison.json").exists()
    markdown = output_md.read_text(encoding="utf-8")
    assert "Latency ratio" in markdown
    assert "retriever" in markdown
