"""Workflow state machine: retrieve → reason → verify → [handoff retry] → done (§7.2.2)."""

from __future__ import annotations

import time
from typing import Any, Mapping

from src.agents.multi.context_filter import select_paragraphs
from src.agents.multi.reasoner import run_reasoner, run_reasoner_retry
from src.agents.multi.retriever import run_retriever
from src.agents.multi.types import MultiAgentResult, StageCall, WorkflowState
from src.agents.multi.verifier import run_verifier
from src.dataset.hotpot import HotpotExample
from src.llm.client import LLMClient
from src.utils.tracing import TraceLogger


def run_workflow(
    example: HotpotExample,
    client: LLMClient,
    config: Mapping[str, Any],
    *,
    tracer: TraceLogger | None = None,
) -> MultiAgentResult:
    """Run the fixed multi-agent workflow for one HotpotQA example."""
    top_k = int(config.get("top_k", 3))
    max_rounds = int(config.get("max_rounds", 6))
    max_retries = int(config.get("max_retries", 1))
    max_total_tokens = int(config.get("max_total_tokens", 20000))

    started = time.perf_counter()
    state = WorkflowState(
        question=example.question,
        paragraphs=example.paragraphs,
        top_k=top_k,
    )

    if not _can_call(state, max_rounds=max_rounds, max_total_tokens=max_total_tokens):
        return _finish(state, started, stop_reason="budget_stop", incomplete=True)

    retriever_output, retriever_call = run_retriever(example, client, top_k=top_k)
    _record(state, retriever_call, example.id, tracer)
    state.selected_indices = list(retriever_output.top_k_indices)
    state.selected_paragraphs = select_paragraphs(example.paragraphs, state.selected_indices)

    if not _can_call(state, max_rounds=max_rounds, max_total_tokens=max_total_tokens):
        return _finish(state, started, stop_reason="budget_stop", incomplete=True)

    reasoner_output, reasoner_call = run_reasoner(
        example, state.selected_paragraphs, client
    )
    _record(state, reasoner_call, example.id, tracer)
    state.reasoner_output = reasoner_output

    if not _can_call(state, max_rounds=max_rounds, max_total_tokens=max_total_tokens):
        return _finish(state, started, stop_reason="budget_stop", incomplete=True)

    verifier_output, verifier_call = run_verifier(
        example,
        client,
        answer=reasoner_output.answer,
        citations=reasoner_output.citations,
        selected=state.selected_paragraphs,
    )
    _record(state, verifier_call, example.id, tracer)
    state.verifier_output = verifier_output

    if verifier_output.passed:
        return _finish(state, started, stop_reason="pass", incomplete=False)

    state.first_issue_code = verifier_output.issue_code
    if state.retries_used >= max_retries:
        return _finish(state, started, stop_reason="still_failing", incomplete=True)

    if not _can_call(state, max_rounds=max_rounds, max_total_tokens=max_total_tokens):
        return _finish(state, started, stop_reason="budget_stop", incomplete=True)

    if tracer is not None:
        tracer.log_handoff(
            example_id=example.id,
            source="verifier",
            target="reasoner",
            attempt=2,
            issue_code=verifier_output.issue_code,
            feedback=verifier_output.feedback,
        )

    retry_output, retry_call = run_reasoner_retry(
        example,
        state.selected_paragraphs,
        client,
        prior_answer=reasoner_output.answer,
        prior_citations=reasoner_output.citations,
        issue_code=verifier_output.issue_code or "unsupported_claim",
        feedback=verifier_output.feedback,
    )
    _record(state, retry_call, example.id, tracer)
    state.reasoner_output = retry_output
    state.retries_used += 1

    if not _can_call(state, max_rounds=max_rounds, max_total_tokens=max_total_tokens):
        return _finish(state, started, stop_reason="budget_stop", incomplete=True)

    second_verifier, second_call = run_verifier(
        example,
        client,
        answer=retry_output.answer,
        citations=retry_output.citations,
        selected=state.selected_paragraphs,
    )
    _record(state, second_call, example.id, tracer)
    state.verifier_output = second_verifier

    if second_verifier.passed:
        return _finish(state, started, stop_reason="pass", incomplete=False)
    if second_verifier.issue_code == state.first_issue_code:
        return _finish(state, started, stop_reason="same_issue", incomplete=True)
    return _finish(state, started, stop_reason="still_failing", incomplete=True)


def _can_call(state: WorkflowState, *, max_rounds: int, max_total_tokens: int) -> bool:
    """Return False if the next LLM call would cross a configured cap."""
    if state.llm_calls >= max_rounds:
        return False
    if state.total_tokens >= max_total_tokens:
        return False
    return True


def _record(
    state: WorkflowState,
    call: StageCall,
    example_id: str,
    tracer: TraceLogger | None,
) -> None:
    state.record_call(call)
    if tracer is None:
        return
    tracer.log_llm_call(
        architecture="multi",
        example_id=example_id,
        stage=call.stage,
        input_tokens=call.input_tokens,
        output_tokens=call.output_tokens,
        latency_ms=call.latency_ms,
        estimated_cost_usd=call.estimated_cost_usd,
        completion=call.completion,
    )


def _finish(
    state: WorkflowState,
    started: float,
    *,
    stop_reason: str,
    incomplete: bool,
) -> MultiAgentResult:
    latency_ms = (time.perf_counter() - started) * 1000.0
    answer = ""
    citations: list[dict[str, int]] = []
    if state.reasoner_output is not None:
        answer = state.reasoner_output.answer
        citations = [citation.as_dict() for citation in state.reasoner_output.citations]
    return MultiAgentResult(
        predicted_answer=answer,
        citations=citations,
        llm_calls=state.llm_calls,
        input_tokens=state.input_tokens,
        output_tokens=state.output_tokens,
        latency_ms=latency_ms,
        orchestration_overhead_ms=max(0.0, latency_ms - state.llm_latency_ms),
        estimated_cost_usd=state.estimated_cost_usd,
        stop_reason=stop_reason,
        incomplete=incomplete,
        top_k_indices=list(state.selected_indices),
        agent_breakdown=_agent_breakdown(state.calls),
        calls=list(state.calls),
    )


def _agent_breakdown(calls: list[StageCall]) -> dict[str, dict[str, float]]:
    breakdown: dict[str, dict[str, float]] = {}
    for call in calls:
        stage = "reasoner" if call.stage == "reasoner_retry" else call.stage
        bucket = breakdown.setdefault(
            stage,
            {"input_tokens": 0.0, "output_tokens": 0.0, "latency_ms": 0.0},
        )
        bucket["input_tokens"] += call.input_tokens
        bucket["output_tokens"] += call.output_tokens
        bucket["latency_ms"] += call.latency_ms
    return breakdown
