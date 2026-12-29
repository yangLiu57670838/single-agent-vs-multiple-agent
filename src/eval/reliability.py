"""Hallucination and mis-citation scoring for HotpotQA traces (§8.1).

These checks are automated proxies. They do not replace a later human audit.
Supporting Facts EM / F1 stays optional for v1.1.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from src.dataset.hotpot import HotpotExample, Paragraph
from src.eval.metrics import mean, normalize_answer

_YES_NO = frozenset({"yes", "no", "noanswer"})


def context_blob(paragraphs: Sequence[Paragraph]) -> str:
    """Join titles and sentences into one searchable context string."""
    parts: list[str] = []
    for paragraph in paragraphs:
        parts.append(paragraph.title)
        parts.extend(paragraph.sentences)
    return "\n".join(parts)


def cited_paragraph_indices(row: Mapping[str, Any]) -> list[int] | None:
    """Read cited paragraph indices from a prediction or trace row."""
    if "cited_paragraphs" in row and row["cited_paragraphs"] is not None:
        return [int(index) for index in row["cited_paragraphs"]]
    citations = row.get("citations")
    if citations is None:
        return None
    indices: list[int] = []
    for citation in citations:
        if isinstance(citation, Mapping) and "paragraph_index" in citation:
            indices.append(int(citation["paragraph_index"]))
        elif isinstance(citation, (list, tuple)) and citation:
            indices.append(int(citation[0]))
        else:
            indices.append(int(citation))
    return indices


def cited_sentences_from_row(
    row: Mapping[str, Any],
    paragraphs: Sequence[Paragraph],
) -> list[str] | None:
    """Resolve cited sentences from a prediction row, if citations exist."""
    if "cited_sentences" in row and row["cited_sentences"] is not None:
        return [str(sentence) for sentence in row["cited_sentences"]]
    citations = row.get("citations")
    if citations is None:
        return None
    by_index = {paragraph.index: paragraph for paragraph in paragraphs}
    sentences: list[str] = []
    for citation in citations:
        if not isinstance(citation, Mapping):
            continue
        paragraph_index = int(citation["paragraph_index"])
        sentence_index = int(citation["sentence_index"])
        paragraph = by_index.get(paragraph_index)
        if paragraph is None or sentence_index < 0 or sentence_index >= len(paragraph.sentences):
            sentences.append("")
            continue
        sentences.append(paragraph.sentences[sentence_index])
    return sentences


def answer_is_grounded(predicted_answer: str, paragraphs: Sequence[Paragraph]) -> bool:
    """Return True if the predicted answer can be found in the provided context.

    Yes/no answers are treated as grounded here. Those questions are scored
    through citations when citations exist.
    """
    normalized_answer = normalize_answer(predicted_answer)
    if not normalized_answer or normalized_answer in _YES_NO:
        return True
    normalized_context = normalize_answer(context_blob(paragraphs))
    if normalized_answer in normalized_context:
        return True
    context_tokens = set(normalized_context.split())
    answer_tokens = [token for token in normalized_answer.split() if len(token) > 2]
    if not answer_tokens:
        return True
    return all(token in context_tokens for token in answer_tokens)


def citations_are_grounded(
    cited_sentences: Sequence[str] | None,
    paragraphs: Sequence[Paragraph],
) -> bool:
    """Return True if every cited sentence appears in the provided context."""
    if cited_sentences is None:
        return True
    normalized_context = normalize_answer(context_blob(paragraphs))
    for sentence in cited_sentences:
        normalized_sentence = normalize_answer(sentence)
        if not normalized_sentence or normalized_sentence not in normalized_context:
            return False
    return True


def flag_hallucination(
    predicted_answer: str,
    paragraphs: Sequence[Paragraph],
    *,
    cited_sentences: Sequence[str] | None = None,
) -> bool:
    """Flag an answer that cites or states facts absent from the context."""
    if not citations_are_grounded(cited_sentences, paragraphs):
        return True
    return not answer_is_grounded(predicted_answer, paragraphs)


def flag_mis_citation(
    cited_indices: Sequence[int] | None,
    example: HotpotExample,
) -> bool | None:
    """Flag citations that point at a paragraph outside the gold supporting facts.

    Returns None when the row has no citations. Single-agent citations are
    optional in v1, so those rows are left unscored.
    """
    if cited_indices is None:
        return None
    gold_titles = {title for title, _sent_id in example.supporting_facts}
    by_index = {paragraph.index: paragraph for paragraph in example.paragraphs}
    if not cited_indices:
        return True
    for index in cited_indices:
        paragraph = by_index.get(int(index))
        if paragraph is None or paragraph.title not in gold_titles:
            return True
    return False


def score_reliability(
    row: Mapping[str, Any],
    example: HotpotExample,
) -> dict[str, bool | None]:
    """Score one prediction row against its HotpotQA example."""
    predicted_answer = str(row.get("predicted_answer", ""))
    cited_sentences = cited_sentences_from_row(row, example.paragraphs)
    cited_indices = cited_paragraph_indices(row)
    return {
        "hallucination": flag_hallucination(
            predicted_answer,
            example.paragraphs,
            cited_sentences=cited_sentences,
        ),
        "mis_citation": flag_mis_citation(cited_indices, example),
    }


def reliability_rates(rows: Iterable[Mapping[str, Any]]) -> dict[str, float | None]:
    """Return hallucination and mis-citation rates from scored prediction rows."""
    scored = list(rows)
    hallucination_values = [
        float(row["hallucination"])
        for row in scored
        if "hallucination" in row and row["hallucination"] is not None
    ]
    mis_citation_values = [
        float(row["mis_citation"])
        for row in scored
        if "mis_citation" in row and row["mis_citation"] is not None
    ]
    return {
        "hallucination_rate": mean(hallucination_values) if hallucination_values else None,
        "mis_citation_rate": mean(mis_citation_values) if mis_citation_values else None,
        "hallucination_n": len(hallucination_values),
        "mis_citation_n": len(mis_citation_values),
    }
