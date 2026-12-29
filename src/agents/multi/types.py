"""Shared types for workflow state, sub-agent inputs/outputs, and supervisor run context."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.dataset.hotpot import Paragraph


ISSUE_CODES = frozenset({"unsupported_claim", "citation_not_in_payload"})


@dataclass(frozen=True)
class Citation:
    """One sentence citation returned by the reasoner."""

    paragraph_index: int
    sentence_index: int

    def as_dict(self) -> dict[str, int]:
        return {
            "paragraph_index": self.paragraph_index,
            "sentence_index": self.sentence_index,
        }


@dataclass(frozen=True)
class CitedFact:
    """One resolved citation the verifier is allowed to see."""

    paragraph_index: int
    sentence_index: int
    title: str
    sentence: str

    def format(self) -> str:
        return (
            f"[{self.paragraph_index}.{self.sentence_index}] "
            f"{self.title}: {self.sentence}"
        )


@dataclass(frozen=True)
class RetrieverOutput:
    top_k_indices: tuple[int, ...]
    rationale: str
    raw_text: str


@dataclass(frozen=True)
class ReasonerOutput:
    answer: str
    citations: tuple[Citation, ...]
    raw_text: str


@dataclass(frozen=True)
class VerifierOutput:
    verdict: str
    issue_code: str | None
    feedback: str
    raw_text: str

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"


@dataclass
class StageCall:
    """Metrics for one sub-agent LLM call."""

    stage: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    completion: str


@dataclass
class MultiAgentResult:
    """One multi-agent answer plus per-stage metrics for that question."""

    predicted_answer: str
    citations: list[dict[str, int]]
    llm_calls: int
    input_tokens: int
    output_tokens: int
    latency_ms: float
    orchestration_overhead_ms: float
    estimated_cost_usd: float
    stop_reason: str
    incomplete: bool
    top_k_indices: list[int]
    agent_breakdown: dict[str, dict[str, float]]
    calls: list[StageCall] = field(default_factory=list)


@dataclass
class WorkflowState:
    """Mutable supervisor state for one question."""

    question: str
    paragraphs: tuple[Paragraph, ...]
    top_k: int
    selected_indices: list[int] = field(default_factory=list)
    selected_paragraphs: tuple[Paragraph, ...] = ()
    reasoner_output: ReasonerOutput | None = None
    verifier_output: VerifierOutput | None = None
    first_issue_code: str | None = None
    retries_used: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    llm_latency_ms: float = 0.0
    calls: list[StageCall] = field(default_factory=list)
    stop_reason: str = "pass"
    incomplete: bool = False

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def record_call(self, call: StageCall) -> None:
        self.calls.append(call)
        self.llm_calls += 1
        self.input_tokens += call.input_tokens
        self.output_tokens += call.output_tokens
        self.estimated_cost_usd += call.estimated_cost_usd
        self.llm_latency_ms += call.latency_ms
