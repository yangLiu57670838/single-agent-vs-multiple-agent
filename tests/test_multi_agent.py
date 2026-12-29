"""Tests for multi-agent context isolation, retry, and the experiment runner."""

from pathlib import Path

from src.agents.multi.context_filter import dropped_paragraph_titles
from src.agents.multi.orchestrator import run_multi_agent
from src.agents.multi.reasoner import build_reasoner_prompt
from src.agents.multi.retriever import build_retriever_prompt
from src.agents.multi.verifier import build_verifier_prompt
from src.agents.multi.types import Citation
from src.dataset.hotpot import HotpotExample, Paragraph
from src.llm.client import LLMClient
from src.runner.experiment import run_multi_experiment
from src.utils.io import read_jsonl
from tests.fakes import FakeOpenAI

PRICING = {"gpt-6.1-terra": {"input_per_1m": 1.0, "output_per_1m": 5.0}}
CONFIG = {"top_k": 3, "max_rounds": 6, "max_retries": 1, "max_total_tokens": 20000}


def _example() -> HotpotExample:
    paragraphs = tuple(
        Paragraph(index, f"Title {index}", (f"Sentence {index} hop fact.", f"Extra {index}."))
        for index in range(10)
    )
    return HotpotExample(
        id="ex1",
        question="Were Title 0 and Title 2 the same?",
        answer="yes",
        type="comparison",
        level="hard",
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


def _prompt_text(call: dict) -> str:
    return call["messages"][0]["content"]


def test_reasoner_prompt_excludes_dropped_paragraphs() -> None:
    example = _example()
    selected = (example.paragraphs[0], example.paragraphs[2], example.paragraphs[7])
    prompt = build_reasoner_prompt(example, selected)
    assert "[0] Title 0" in prompt
    assert "[2] Title 2" in prompt
    for title in dropped_paragraph_titles(example, [0, 2, 7]):
        assert title not in prompt


def test_verifier_prompt_excludes_uncited_sentences() -> None:
    example = _example()
    selected = (example.paragraphs[0], example.paragraphs[2], example.paragraphs[7])
    prompt = build_verifier_prompt(
        example,
        answer="yes",
        citations=(Citation(0, 0), Citation(2, 0)),
        selected=selected,
    )
    assert "Sentence 0 hop fact." in prompt
    assert "Sentence 2 hop fact." in prompt
    assert "Extra 0." not in prompt
    assert "Title 7" not in prompt
    assert "Sentence 7 hop fact." not in prompt


def test_retriever_prompt_sees_all_ten_paragraphs() -> None:
    prompt = build_retriever_prompt(_example(), top_k=3)
    for index in range(10):
        assert f"[{index}] Title {index}" in prompt


def test_reasoner_and_verifier_prompts_forbid_refusal_answers() -> None:
    example = _example()
    selected = (example.paragraphs[0], example.paragraphs[2], example.paragraphs[7])
    reasoner_prompt = build_reasoner_prompt(example, selected)
    verifier_prompt = build_verifier_prompt(
        example,
        answer="yes",
        citations=(Citation(0, 0), Citation(2, 0)),
        selected=selected,
    )
    assert "cannot be determined" in reasoner_prompt
    assert "answer yes or no" in reasoner_prompt
    assert "cannot be determined" in verifier_prompt
    assert "yes/no answer can pass" in verifier_prompt


def test_workflow_pass_path_uses_three_calls() -> None:
    client, fake = _client(
        [
            '{"top_k_indices": [0, 2, 7], "rationale": "two hops"}',
            '{"answer": "yes", "citations": [{"paragraph_index": 0, "sentence_index": 0}, {"paragraph_index": 2, "sentence_index": 0}]}',
            '{"verdict": "pass", "issue_code": null, "feedback": ""}',
        ]
    )
    result = run_multi_agent(_example(), client, config=CONFIG)
    assert result.predicted_answer == "yes"
    assert result.stop_reason == "pass"
    assert result.incomplete is False
    assert result.llm_calls == 3
    assert result.top_k_indices == [0, 2, 7]
    reasoner_prompt = _prompt_text(fake.calls[1])
    assert "Title 1" not in reasoner_prompt
    verifier_prompt = _prompt_text(fake.calls[2])
    assert "Extra 0." not in verifier_prompt
    assert set(result.agent_breakdown) == {"retriever", "reasoner", "verifier"}


def test_workflow_retries_once_after_verifier_fail(tmp_path: Path) -> None:
    from src.utils.tracing import TraceLogger

    client, fake = _client(
        [
            '{"top_k_indices": [0, 2, 7], "rationale": "two hops"}',
            '{"answer": "no", "citations": [{"paragraph_index": 0, "sentence_index": 0}]}',
            '{"verdict": "fail", "issue_code": "unsupported_claim", "feedback": "The cited sentence does not say no."}',
            '{"answer": "yes", "citations": [{"paragraph_index": 0, "sentence_index": 0}, {"paragraph_index": 2, "sentence_index": 0}]}',
            '{"verdict": "pass", "issue_code": null, "feedback": ""}',
        ]
    )
    tracer = TraceLogger(tmp_path / "traces.jsonl")
    result = run_multi_agent(_example(), client, config=CONFIG, tracer=tracer)
    assert result.predicted_answer == "yes"
    assert result.stop_reason == "pass"
    assert result.llm_calls == 5
    retry_prompt = _prompt_text(fake.calls[3])
    assert "unsupported_claim" in retry_prompt
    assert "Title 1" not in retry_prompt
    events = [row["event"] for row in tracer.events]
    assert "handoff" in events


def test_workflow_stops_on_same_issue() -> None:
    client, _fake = _client(
        [
            '{"top_k_indices": [0, 2, 7], "rationale": "two hops"}',
            '{"answer": "no", "citations": [{"paragraph_index": 0, "sentence_index": 0}]}',
            '{"verdict": "fail", "issue_code": "unsupported_claim", "feedback": "gap"}',
            '{"answer": "maybe", "citations": [{"paragraph_index": 0, "sentence_index": 0}]}',
            '{"verdict": "fail", "issue_code": "unsupported_claim", "feedback": "still a gap"}',
        ]
    )
    result = run_multi_agent(_example(), client, config=CONFIG)
    assert result.predicted_answer == "maybe"
    assert result.stop_reason == "same_issue"
    assert result.incomplete is True
    assert result.llm_calls == 5


def test_workflow_budget_stop_skips_later_calls() -> None:
    client, fake = _client(
        ['{"top_k_indices": [0, 2, 7], "rationale": "two hops"}']
    )
    result = run_multi_agent(
        _example(),
        client,
        config={"top_k": 3, "max_rounds": 6, "max_retries": 1, "max_total_tokens": 1},
    )
    assert result.stop_reason == "budget_stop"
    assert result.incomplete is True
    assert result.llm_calls == 1
    assert len(fake.calls) == 1


def test_multi_runner_writes_citations_and_breakdown(tmp_path: Path) -> None:
    client, _fake = _client(
        [
            '{"top_k_indices": [0, 2, 7], "rationale": "two hops"}',
            '{"answer": "yes", "citations": [{"paragraph_index": 0, "sentence_index": 0}, {"paragraph_index": 2, "sentence_index": 0}]}',
            '{"verdict": "pass", "issue_code": null, "feedback": ""}',
        ]
    )
    metrics = run_multi_experiment(
        examples=[_example()],
        client=client,
        output_dir=tmp_path,
        multi_config=CONFIG,
        resume=False,
    )
    predictions = read_jsonl(tmp_path / "predictions.jsonl")
    assert metrics["n"] == 1
    assert metrics["em"] == 1.0
    assert predictions[0]["architecture"] == "multi"
    assert predictions[0]["citations"]
    assert predictions[0]["mis_citation"] is False
    assert "retriever" in predictions[0]["agent_breakdown"]
