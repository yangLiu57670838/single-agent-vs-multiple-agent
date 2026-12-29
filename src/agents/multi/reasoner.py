"""Reasoner sub-agent (LLM): multi-hop reasoning over supervisor-filtered paragraphs only."""

from __future__ import annotations

from typing import Sequence

from src.agents.base import call_subagent, fill_prompt, load_prompt_template, prompt_path
from src.agents.multi.context_filter import (
    parse_citations,
    reasoner_payload,
    reasoner_retry_payload,
)
from src.agents.multi.types import Citation, ReasonerOutput, StageCall
from src.dataset.hotpot import HotpotExample, Paragraph
from src.eval.parse import parse_json_object
from src.llm.client import LLMClient

PROMPT_PATH = prompt_path("reasoner.txt")
RETRY_PROMPT_PATH = prompt_path("reasoner_retry.txt")


def build_reasoner_prompt(
    example: HotpotExample,
    selected: Sequence[Paragraph],
) -> str:
    """Fill the first-pass reasoner prompt with the kept paragraphs only."""
    return fill_prompt(load_prompt_template(PROMPT_PATH), reasoner_payload(example, selected))


def build_reasoner_retry_prompt(
    example: HotpotExample,
    selected: Sequence[Paragraph],
    *,
    prior_answer: str,
    prior_citations: Sequence[Citation],
    issue_code: str,
    feedback: str,
) -> str:
    """Fill the retry prompt with the same paragraphs and the verifier handoff."""
    values = reasoner_retry_payload(
        example,
        selected,
        prior_answer=prior_answer,
        prior_citations=prior_citations,
        issue_code=issue_code,
        feedback=feedback,
    )
    return fill_prompt(load_prompt_template(RETRY_PROMPT_PATH), values)


def parse_reasoner_output(text: str) -> ReasonerOutput:
    """Parse the reasoner JSON answer and citations."""
    try:
        payload = parse_json_object(text)
        answer = str(payload.get("answer", "")).strip()
        citations = parse_citations(payload.get("citations", []))
    except ValueError:
        answer = ""
        citations = ()
    return ReasonerOutput(answer=answer, citations=citations, raw_text=text)


def run_reasoner(
    example: HotpotExample,
    selected: Sequence[Paragraph],
    client: LLMClient,
) -> tuple[ReasonerOutput, StageCall]:
    """Call the first-pass reasoner on the scoped paragraphs."""
    prompt = build_reasoner_prompt(example, selected)
    call = call_subagent(client, prompt, stage="reasoner")
    return parse_reasoner_output(call.completion), call


def run_reasoner_retry(
    example: HotpotExample,
    selected: Sequence[Paragraph],
    client: LLMClient,
    *,
    prior_answer: str,
    prior_citations: Sequence[Citation],
    issue_code: str,
    feedback: str,
) -> tuple[ReasonerOutput, StageCall]:
    """Call the reasoner once more with the verifier handoff payload."""
    prompt = build_reasoner_retry_prompt(
        example,
        selected,
        prior_answer=prior_answer,
        prior_citations=prior_citations,
        issue_code=issue_code,
        feedback=feedback,
    )
    call = call_subagent(client, prompt, stage="reasoner_retry")
    return parse_reasoner_output(call.completion), call
