"""Tests for the single-agent prompt, turn cap, and experiment runner."""

from pathlib import Path

from src.agents.single import build_single_agent_prompt, run_single_agent
from src.dataset.hotpot import HotpotExample, Paragraph
from src.llm.client import LLMClient
from src.runner.experiment import run_single_experiment
from src.utils.io import read_jsonl
from tests.fakes import FakeOpenAI

PRICING = {"gpt-6.1-terra": {"input_per_1m": 1.0, "output_per_1m": 5.0}}


def _example() -> HotpotExample:
    paragraphs = tuple(
        Paragraph(index, f"Title {index}", (f"Sentence {index}.",))
        for index in range(10)
    )
    return HotpotExample(
        id="ex1",
        question="Were Scott Derrickson and Ed Wood of the same nationality?",
        answer="yes",
        type="comparison",
        level="easy",
        paragraphs=paragraphs,
        supporting_facts=(("Title 0", 0), ("Title 2", 0)),
    )


def _client(texts: list[str]) -> tuple[LLMClient, FakeOpenAI]:
    fake = FakeOpenAI(texts)
    client = LLMClient(
        model="gpt-6.1-terra",
        temperature=0,
        reasoning_effort="none",
        max_output_tokens=1024,
        pricing=PRICING,
        openai_client=fake,
    )
    return client, fake


def test_prompt_includes_question_and_all_ten_paragraphs() -> None:
    prompt = build_single_agent_prompt(_example())
    assert "Were Scott Derrickson and Ed Wood of the same nationality?" in prompt
    assert "{{question}}" not in prompt
    assert "{{paragraphs}}" not in prompt
    for index in range(10):
        assert f"[{index}] Title {index}" in prompt
        assert f"[{index}.0] Sentence {index}." in prompt
    assert "FINAL ANSWER:" in prompt


def test_single_agent_stops_after_final_answer() -> None:
    client, fake = _client(["Hop one.\nFINAL ANSWER: yes"])
    result = run_single_agent(_example(), client, max_turns=3)
    assert result.predicted_answer == "yes"
    assert result.llm_calls == 1
    assert result.incomplete is False
    assert result.stop_reason == "final_answer"
    assert len(fake.calls) == 1
    assert fake.calls[0]["temperature"] == 0
    assert fake.calls[0]["reasoning_effort"] == "none"


def test_single_agent_retries_until_final_answer_or_cap() -> None:
    client, fake = _client(
        [
            "Still reading.",
            "Need one more hop.",
            "FINAL ANSWER: yes",
        ]
    )
    result = run_single_agent(_example(), client, max_turns=3)
    assert result.predicted_answer == "yes"
    assert result.llm_calls == 3
    assert len(fake.calls) == 3
    follow_up = fake.calls[1]["messages"]
    assert follow_up[-1]["role"] == "user"
    assert "FINAL ANSWER:" in follow_up[-1]["content"]


def test_single_agent_marks_incomplete_when_answer_never_parses() -> None:
    client, _fake = _client(["no answer line", "still missing", "again missing"])
    result = run_single_agent(_example(), client, max_turns=3)
    assert result.predicted_answer == ""
    assert result.incomplete is True
    assert result.stop_reason == "max_turns"
    assert result.llm_calls == 3


def test_runner_writes_predictions_metrics_and_traces(tmp_path: Path) -> None:
    client, _fake = _client(["FINAL ANSWER: yes"])
    metrics = run_single_experiment(
        examples=[_example()],
        client=client,
        output_dir=tmp_path,
        max_turns=3,
        resume=False,
    )
    predictions = read_jsonl(tmp_path / "predictions.jsonl")
    traces = read_jsonl(tmp_path / "traces.jsonl")
    assert metrics["n"] == 1
    assert metrics["em"] == 1.0
    assert predictions[0]["predicted_answer"] == "yes"
    assert predictions[0]["architecture"] == "single"
    assert predictions[0]["llm_calls"] == 1
    assert (tmp_path / "metrics.json").exists()
    assert any(row["event"] == "llm_call" for row in traces)


def test_runner_resume_skips_completed_ids(tmp_path: Path) -> None:
    first_client, first_fake = _client(["FINAL ANSWER: yes"])
    run_single_experiment(
        examples=[_example()],
        client=first_client,
        output_dir=tmp_path,
        resume=False,
    )
    second_client, second_fake = _client(["FINAL ANSWER: no"])
    metrics = run_single_experiment(
        examples=[_example()],
        client=second_client,
        output_dir=tmp_path,
        resume=True,
    )
    predictions = read_jsonl(tmp_path / "predictions.jsonl")
    assert len(first_fake.calls) == 1
    assert second_fake.calls == []
    assert predictions[0]["predicted_answer"] == "yes"
    assert metrics["em"] == 1.0
