"""Tests for trace logging and comparison file generation."""

from pathlib import Path

from src.dataset.hotpot import HotpotExample, Paragraph
from src.eval.compare import write_comparison
from src.llm.client import LLMClient
from src.runner.experiment import run_both_experiment
from src.utils.io import read_jsonl, write_json, write_jsonl
from src.utils.tracing import TraceLogger
from tests.fakes import FakeOpenAI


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


def test_both_runner_writes_two_arms_and_comparison(tmp_path: Path) -> None:
    paragraphs = tuple(
        Paragraph(index, f"Title {index}", (f"Sentence {index} hop fact.", f"Extra {index}."))
        for index in range(10)
    )
    example = HotpotExample(
        id="ex1",
        question="Were Title 0 and Title 2 the same?",
        answer="yes",
        type="comparison",
        level="hard",
        paragraphs=paragraphs,
        supporting_facts=(("Title 0", 0), ("Title 2", 0)),
    )
    fake = FakeOpenAI(
        [
            "FINAL ANSWER: yes",
            '{"top_k_indices": [0, 2, 7], "rationale": "two hops"}',
            '{"answer": "yes", "citations": [{"paragraph_index": 0, "sentence_index": 0}, {"paragraph_index": 2, "sentence_index": 0}]}',
            '{"verdict": "pass", "issue_code": null, "feedback": ""}',
        ]
    )
    client = LLMClient(
        model="gpt-6.1-terra",
        temperature=0,
        reasoning_effort="none",
        max_output_tokens=1024,
        pricing={"gpt-6.1-terra": {"input_per_1m": 1.0, "output_per_1m": 5.0}},
        openai_client=fake,
    )
    subset_path = tmp_path / "subset.json"
    subset_path.write_text('["ex1"]\n', encoding="utf-8")
    result = run_both_experiment(
        examples=[example],
        client=client,
        output_dir=tmp_path / "run",
        experiment_config={"model": "gpt-6.1-terra", "max_turns": 3},
        subset_path=subset_path,
        model="gpt-6.1-terra",
        multi_config={"top_k": 3, "max_rounds": 6, "max_retries": 1, "max_total_tokens": 20000},
        resume=False,
    )
    run_dir = tmp_path / "run"
    assert result["single"]["em"] == 1.0
    assert result["multi"]["em"] == 1.0
    assert (run_dir / "single" / "predictions.jsonl").exists()
    assert (run_dir / "multi" / "predictions.jsonl").exists()
    assert (run_dir / "comparison.md").exists()
    assert (run_dir / "comparison.json").exists()
    assert result["comparison"]["quality_winner"] == "tie"
