"""Single-agent baseline solver: question + all 10 paragraphs (§7.1)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.dataset.hotpot import HotpotExample
from src.eval.parse import parse_final_answer
from src.llm.client import LLMClient
from src.utils.io import REPO_ROOT
from src.utils.tracing import TraceLogger

DEFAULT_PROMPT_PATH = REPO_ROOT / "prompts" / "single_agent.txt"
CONTINUE_PROMPT = (
    "Continue from the paragraphs already given. "
    "End with this line and write nothing after it:\n"
    "FINAL ANSWER: <short phrase>"
)


@dataclass
class SingleAgentResult:
    """One single-agent answer plus the call metrics for that question."""

    predicted_answer: str
    raw_completions: list[str]
    llm_calls: int
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    stop_reason: str
    incomplete: bool
    turns: list[dict[str, Any]] = field(default_factory=list)


def load_prompt_template(path: str | Path = DEFAULT_PROMPT_PATH) -> str:
    """Load a prompt file and drop leading draft-comment lines."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    body = [line for line in lines if not line.startswith("#")]
    return "\n".join(body).strip() + "\n"


def build_single_agent_prompt(
    example: HotpotExample,
    *,
    template: str | None = None,
) -> str:
    """Fill the single-agent prompt with the question and all 10 paragraphs."""
    prompt = template if template is not None else load_prompt_template()
    filled = prompt.replace("{{question}}", example.question).replace(
        "{{paragraphs}}", example.format_context()
    )
    if "{{question}}" in filled or "{{paragraphs}}" in filled:
        raise ValueError("single-agent prompt still has unfilled placeholders")
    return filled


def run_single_agent(
    example: HotpotExample,
    client: LLMClient,
    *,
    max_turns: int = 3,
    prompt_template: str | None = None,
    tracer: TraceLogger | None = None,
) -> SingleAgentResult:
    """Answer one HotpotQA example with the single-agent baseline.

    The same 10 paragraphs stay in context on every turn. The loop stops when
    a ``FINAL ANSWER:`` line is parsed, or when ``max_turns`` is reached.
    """
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")

    prompt = build_single_agent_prompt(example, template=prompt_template)
    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    started = time.perf_counter()
    completions: list[str] = []
    turns: list[dict[str, Any]] = []
    input_tokens = 0
    output_tokens = 0
    cost = 0.0
    predicted_answer = ""
    stop_reason = "max_turns"
    incomplete = True

    for turn in range(1, max_turns + 1):
        response = client.complete(messages, stage="single")
        completions.append(response.text)
        input_tokens += response.input_tokens
        output_tokens += response.output_tokens
        cost += response.estimated_cost_usd
        turn_row = {
            "turn": turn,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "latency_ms": response.latency_ms,
            "estimated_cost_usd": response.estimated_cost_usd,
            "completion": response.text,
        }
        turns.append(turn_row)
        if tracer is not None:
            tracer.log_llm_call(
                architecture="single",
                example_id=example.id,
                stage="single",
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_ms=response.latency_ms,
                estimated_cost_usd=response.estimated_cost_usd,
                completion=response.text,
                turn=turn,
            )
        try:
            predicted_answer = parse_final_answer(response.text)
            stop_reason = "final_answer"
            incomplete = False
            break
        except ValueError:
            if turn >= max_turns:
                break
            messages.append({"role": "assistant", "content": response.text})
            messages.append({"role": "user", "content": CONTINUE_PROMPT})

    latency_ms = (time.perf_counter() - started) * 1000.0
    return SingleAgentResult(
        predicted_answer=predicted_answer,
        raw_completions=completions,
        llm_calls=len(completions),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        estimated_cost_usd=cost,
        stop_reason=stop_reason,
        incomplete=incomplete,
        turns=turns,
    )
