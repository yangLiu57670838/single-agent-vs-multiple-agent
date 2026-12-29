"""Context isolation policy: build scoped prompt payloads per sub-agent (§7.2.4)."""

from __future__ import annotations

from typing import Sequence

from src.agents.multi.types import Citation, CitedFact
from src.dataset.hotpot import HotpotExample, Paragraph, format_paragraphs


def paragraph_map(paragraphs: Sequence[Paragraph]) -> dict[int, Paragraph]:
    """Index paragraphs by their stable example index."""
    return {paragraph.index: paragraph for paragraph in paragraphs}


def select_paragraphs(
    paragraphs: Sequence[Paragraph],
    indices: Sequence[int],
) -> tuple[Paragraph, ...]:
    """Keep only the requested paragraphs, preserving original indices."""
    by_index = paragraph_map(paragraphs)
    selected: list[Paragraph] = []
    seen: set[int] = set()
    for index in indices:
        paragraph = by_index.get(int(index))
        if paragraph is None or paragraph.index in seen:
            continue
        selected.append(paragraph)
        seen.add(paragraph.index)
    return tuple(selected)


def normalize_top_k_indices(
    raw_indices: Sequence[object],
    *,
    available: Sequence[Paragraph],
    top_k: int,
) -> list[int]:
    """Keep unique in-range indices and pad to ``top_k`` if the model returned fewer."""
    valid = {paragraph.index for paragraph in available}
    selected: list[int] = []
    for raw in raw_indices:
        try:
            index = int(raw)
        except (TypeError, ValueError):
            continue
        if index in valid and index not in selected:
            selected.append(index)
        if len(selected) == top_k:
            return selected
    for paragraph in available:
        if paragraph.index not in selected:
            selected.append(paragraph.index)
        if len(selected) == top_k:
            break
    return selected


def parse_citations(raw_citations: object) -> tuple[Citation, ...]:
    """Normalize reasoner citations into typed paragraph/sentence pairs."""
    if not isinstance(raw_citations, list):
        return ()
    citations: list[Citation] = []
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        if "paragraph_index" not in item or "sentence_index" not in item:
            continue
        try:
            citations.append(
                Citation(
                    paragraph_index=int(item["paragraph_index"]),
                    sentence_index=int(item["sentence_index"]),
                )
            )
        except (TypeError, ValueError):
            continue
    return tuple(citations)


def resolve_citations(
    example: HotpotExample,
    citations: Sequence[Citation],
    *,
    allowed_paragraphs: Sequence[Paragraph] | None = None,
) -> tuple[CitedFact, ...]:
    """Resolve citations to title + sentence. Unresolved citations are dropped."""
    allowed = paragraph_map(allowed_paragraphs or example.paragraphs)
    facts: list[CitedFact] = []
    for citation in citations:
        paragraph = allowed.get(citation.paragraph_index)
        if paragraph is None:
            continue
        if citation.sentence_index < 0 or citation.sentence_index >= len(paragraph.sentences):
            continue
        facts.append(
            CitedFact(
                paragraph_index=citation.paragraph_index,
                sentence_index=citation.sentence_index,
                title=paragraph.title,
                sentence=paragraph.sentences[citation.sentence_index],
            )
        )
    return tuple(facts)


def format_citations(citations: Sequence[Citation]) -> str:
    """Format citations for the retry and verifier prompts."""
    if not citations:
        return "(none)"
    return "\n".join(
        f"[{citation.paragraph_index}.{citation.sentence_index}]" for citation in citations
    )


def format_cited_facts(facts: Sequence[CitedFact]) -> str:
    """Format resolved sentences for the verifier. Uncited paragraphs stay out."""
    if not facts:
        return "(none)"
    return "\n".join(fact.format() for fact in facts)


def retriever_payload(example: HotpotExample) -> dict[str, str]:
    """Retriever sees the question and all 10 paragraphs."""
    return {
        "question": example.question,
        "paragraphs": example.format_context(),
    }


def reasoner_payload(
    example: HotpotExample,
    selected: Sequence[Paragraph],
) -> dict[str, str]:
    """Reasoner sees the question and the supervisor-kept paragraphs only."""
    return {
        "question": example.question,
        "paragraphs": format_paragraphs(selected),
    }


def reasoner_retry_payload(
    example: HotpotExample,
    selected: Sequence[Paragraph],
    *,
    prior_answer: str,
    prior_citations: Sequence[Citation],
    issue_code: str,
    feedback: str,
) -> dict[str, str]:
    """Retry reasoner sees the same top-k plus the scoped verifier handoff."""
    payload = reasoner_payload(example, selected)
    payload.update(
        {
            "prior_answer": prior_answer,
            "prior_citations": format_citations(prior_citations),
            "issue_code": issue_code,
            "feedback": feedback,
        }
    )
    return payload


def verifier_payload(
    example: HotpotExample,
    *,
    answer: str,
    citations: Sequence[Citation],
    cited_facts: Sequence[CitedFact],
) -> dict[str, str]:
    """Verifier sees the question, answer, citation list, and resolved sentences."""
    return {
        "question": example.question,
        "answer": answer,
        "citations": format_citations(citations),
        "cited_facts": format_cited_facts(cited_facts),
    }


def dropped_paragraph_titles(
    example: HotpotExample,
    selected_indices: Sequence[int],
) -> list[str]:
    """Return titles the reasoner must not see. Used by isolation tests."""
    selected = set(int(index) for index in selected_indices)
    return [
        paragraph.title
        for paragraph in example.paragraphs
        if paragraph.index not in selected
    ]
