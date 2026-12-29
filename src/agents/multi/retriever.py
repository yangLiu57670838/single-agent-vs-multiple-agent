"""Retriever sub-agent (LLM): rank and select top-k paragraphs from all 10 provided contexts."""

from __future__ import annotations

from src.agents.base import call_subagent, fill_prompt, load_prompt_template, prompt_path
from src.agents.multi.context_filter import normalize_top_k_indices, retriever_payload
from src.agents.multi.types import RetrieverOutput, StageCall
from src.dataset.hotpot import HotpotExample
from src.eval.parse import parse_json_object
from src.llm.client import LLMClient

PROMPT_PATH = prompt_path("retriever.txt")


def build_retriever_prompt(example: HotpotExample, *, top_k: int) -> str:
    """Fill the retriever prompt with the question, top_k, and all paragraphs."""
    values = retriever_payload(example)
    values["top_k"] = str(top_k)
    return fill_prompt(load_prompt_template(PROMPT_PATH), values)


def parse_retriever_output(
    text: str,
    example: HotpotExample,
    *,
    top_k: int,
) -> RetrieverOutput:
    """Parse retriever JSON and normalize the returned paragraph indices."""
    try:
        payload = parse_json_object(text)
        raw_indices = payload.get("top_k_indices", [])
        rationale = str(payload.get("rationale", "")).strip()
    except ValueError:
        raw_indices = []
        rationale = ""
    if not isinstance(raw_indices, list):
        raw_indices = []
    indices = normalize_top_k_indices(
        raw_indices,
        available=example.paragraphs,
        top_k=top_k,
    )
    return RetrieverOutput(
        top_k_indices=tuple(indices),
        rationale=rationale,
        raw_text=text,
    )


def run_retriever(
    example: HotpotExample,
    client: LLMClient,
    *,
    top_k: int,
) -> tuple[RetrieverOutput, StageCall]:
    """Call the retriever once and return parsed indices plus call metrics."""
    prompt = build_retriever_prompt(example, top_k=top_k)
    call = call_subagent(client, prompt, stage="retriever")
    return parse_retriever_output(call.completion, example, top_k=top_k), call
