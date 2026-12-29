"""Verifier sub-agent (LLM): validate answer grounding in cited facts; return pass/fail + feedback."""

from __future__ import annotations

from typing import Sequence

from src.agents.base import call_subagent, fill_prompt, load_prompt_template, prompt_path
from src.agents.multi.context_filter import resolve_citations, verifier_payload
from src.agents.multi.types import ISSUE_CODES, Citation, VerifierOutput, StageCall
from src.dataset.hotpot import HotpotExample, Paragraph
from src.eval.parse import parse_json_object
from src.llm.client import LLMClient

PROMPT_PATH = prompt_path("verifier.txt")


def build_verifier_prompt(
    example: HotpotExample,
    *,
    answer: str,
    citations: Sequence[Citation],
    selected: Sequence[Paragraph],
) -> str:
    """Fill the verifier prompt with the answer and resolved cited sentences only."""
    cited_facts = resolve_citations(example, citations, allowed_paragraphs=selected)
    values = verifier_payload(
        example,
        answer=answer,
        citations=citations,
        cited_facts=cited_facts,
    )
    return fill_prompt(load_prompt_template(PROMPT_PATH), values)


def parse_verifier_output(text: str) -> VerifierOutput:
    """Parse the verifier JSON verdict, issue code, and feedback."""
    try:
        payload = parse_json_object(text)
    except ValueError:
        return VerifierOutput(
            verdict="fail",
            issue_code="unsupported_claim",
            feedback="Verifier output was not valid JSON.",
            raw_text=text,
        )

    verdict = str(payload.get("verdict", "")).strip().lower()
    if verdict not in {"pass", "fail"}:
        verdict = "fail"
    raw_issue = payload.get("issue_code")
    issue_code = None if raw_issue in (None, "", "null") else str(raw_issue).strip()
    feedback = str(payload.get("feedback", "")).strip()
    if verdict == "pass":
        return VerifierOutput(
            verdict="pass",
            issue_code=None,
            feedback="",
            raw_text=text,
        )
    if issue_code not in ISSUE_CODES:
        issue_code = "unsupported_claim"
    return VerifierOutput(
        verdict="fail",
        issue_code=issue_code,
        feedback=feedback,
        raw_text=text,
    )


def run_verifier(
    example: HotpotExample,
    client: LLMClient,
    *,
    answer: str,
    citations: Sequence[Citation],
    selected: Sequence[Paragraph],
) -> tuple[VerifierOutput, StageCall]:
    """Call the verifier on the scoped answer payload."""
    prompt = build_verifier_prompt(
        example,
        answer=answer,
        citations=citations,
        selected=selected,
    )
    call = call_subagent(client, prompt, stage="verifier")
    return parse_verifier_output(call.completion), call
