"""Tests for HotpotQA answer normalization, EM, F1, and run summaries."""

from src.eval.metrics import (
    aggregate_answer_scores,
    exact_match_score,
    f1_score,
    normalize_answer,
    score_answer,
    summarize_run,
)


def test_normalize_strips_case_punctuation_and_articles() -> None:
    assert normalize_answer("The Chief of Protocol.") == "chief of protocol"


def test_exact_match_after_normalization() -> None:
    assert exact_match_score("The Chief of Protocol.", "chief of protocol") == 1.0
    assert exact_match_score("yes", "no") == 0.0


def test_partial_f1_and_yes_no_mismatch() -> None:
    f1, _precision, _recall = f1_score("Shirley Temple", "Shirley Temple Black")
    assert f1 == 0.8
    yes_no_f1, _p, _r = f1_score("yes", "no")
    assert yes_no_f1 == 0.0


def test_score_answer_returns_em_and_f1() -> None:
    score = score_answer("The Chief of Protocol.", "Chief of Protocol")
    assert score.exact_match == 1.0
    assert score.f1 == 1.0


def test_aggregate_breaks_down_by_type_and_level() -> None:
    rows = [
        {
            "predicted_answer": "yes",
            "gold_answer": "yes",
            "type": "comparison",
            "level": "easy",
        },
        {
            "predicted_answer": "no",
            "gold_answer": "yes",
            "type": "bridge",
            "level": "hard",
        },
    ]
    summary = aggregate_answer_scores(rows)
    assert summary["n"] == 2
    assert summary["em"] == 0.5
    assert summary["by_type"]["comparison"]["em"] == 1.0
    assert summary["by_level"]["hard"]["em"] == 0.0


def test_summarize_run_computes_cost_and_latency() -> None:
    rows = [
        {
            "em": 1,
            "f1": 1.0,
            "type": "bridge",
            "level": "easy",
            "latency_ms": 1000,
            "input_tokens": 100,
            "output_tokens": 20,
            "llm_calls": 1,
            "estimated_cost_usd": 0.002,
            "architecture": "single",
        },
        {
            "em": 0,
            "f1": 0.0,
            "type": "bridge",
            "level": "hard",
            "latency_ms": 3000,
            "input_tokens": 100,
            "output_tokens": 20,
            "llm_calls": 1,
            "estimated_cost_usd": 0.002,
            "architecture": "single",
        },
    ]
    summary = summarize_run(rows)
    assert summary["em"] == 0.5
    assert summary["correct_count"] == 1.0
    assert summary["tokens"]["total"] == 240
    assert summary["cost_per_correct_answer"] == 0.004
    assert summary["latency_ms"]["p50"] == 2000
