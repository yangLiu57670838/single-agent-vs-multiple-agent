"""Load HotpotQA distractor examples and format paragraphs for prompts (§6.5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DATASET_NAME = "hotpotqa/hotpot_qa"
DATASET_CONFIG = "distractor"
DEFAULT_SPLIT = "validation"


@dataclass(frozen=True)
class Paragraph:
    """One context paragraph. `index` is stable inside an example."""

    index: int
    title: str
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class HotpotExample:
    """One HotpotQA distractor question with normalized paragraph context."""

    id: str
    question: str
    answer: str
    type: str
    level: str
    paragraphs: tuple[Paragraph, ...]
    supporting_facts: tuple[tuple[str, int], ...]

    def format_context(self, paragraphs: Sequence[Paragraph] | None = None) -> str:
        """Return the shared prompt block for these paragraphs."""
        return format_paragraphs(self.paragraphs if paragraphs is None else paragraphs)


def load_hotpot(
    split: str = DEFAULT_SPLIT,
    *,
    name: str = DATASET_NAME,
    config: str = DATASET_CONFIG,
) -> list[HotpotExample]:
    """Load a HotpotQA split and return normalized examples."""
    from datasets import load_dataset

    dataset = load_dataset(name, config, split=split)
    return [example_from_row(row) for row in dataset]


def select_examples(
    examples: Sequence[HotpotExample],
    ids: Sequence[str],
) -> list[HotpotExample]:
    """Return examples in the saved subset order.

    Both architectures must use this order so they score the same questions.
    """
    if not ids:
        raise ValueError("subset ids must not be empty")
    by_id = {example.id: example for example in examples}
    missing = [example_id for example_id in ids if example_id not in by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise KeyError(
            f"{len(missing)} subset ids were not found in the loaded split, including: {preview}"
        )
    return [by_id[example_id] for example_id in ids]


def load_hotpot_subset(
    subset_path: str | Path,
    *,
    split: str | None = None,
    name: str = DATASET_NAME,
    config: str = DATASET_CONFIG,
) -> list[HotpotExample]:
    """Load HotpotQA examples for the IDs saved in a subset JSON file."""
    from src.utils.io import load_json, load_subset_ids

    payload = load_json(subset_path)
    ids = load_subset_ids(subset_path)
    split_name = split
    if split_name is None and isinstance(payload, Mapping):
        split_name = str(payload.get("split") or DEFAULT_SPLIT)
    examples = load_hotpot(split_name or DEFAULT_SPLIT, name=name, config=config)
    return select_examples(examples, ids)


def example_from_row(row: Mapping[str, Any]) -> HotpotExample:
    """Convert one Hugging Face row into a HotpotExample."""
    paragraphs = paragraphs_from_context(row["context"])
    return HotpotExample(
        id=str(row["id"]),
        question=str(row["question"]),
        answer=str(row["answer"]),
        type=str(row["type"]),
        level=str(row["level"]),
        paragraphs=paragraphs,
        supporting_facts=supporting_facts_from_row(row.get("supporting_facts")),
    )


def paragraphs_from_context(context: Any) -> tuple[Paragraph, ...]:
    """Normalize Hugging Face context into indexed paragraphs.

    The distractor split stores context as ``{"title": [...], "sentences": [[...], ...]}``.
    Some dumps use a list of ``[title, sentences]`` pairs. Both are accepted.
    """
    if isinstance(context, Mapping):
        titles = list(context["title"])
        sentence_lists = list(context["sentences"])
        if len(titles) != len(sentence_lists):
            raise ValueError(
                f"context title/sentences length mismatch: {len(titles)} vs {len(sentence_lists)}"
            )
        pairs = zip(titles, sentence_lists)
    else:
        pairs = ((item[0], item[1]) for item in context)

    paragraphs = []
    for index, (title, sentences) in enumerate(pairs):
        paragraphs.append(
            Paragraph(
                index=index,
                title=str(title),
                sentences=tuple(str(sentence) for sentence in sentences),
            )
        )
    return tuple(paragraphs)


def supporting_facts_from_row(raw: Any) -> tuple[tuple[str, int], ...]:
    """Normalize supporting facts to ``(title, sent_id)`` pairs."""
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        titles = list(raw["title"])
        sent_ids = list(raw["sent_id"])
        if len(titles) != len(sent_ids):
            raise ValueError(
                f"supporting_facts title/sent_id length mismatch: {len(titles)} vs {len(sent_ids)}"
            )
        return tuple((str(title), int(sent_id)) for title, sent_id in zip(titles, sent_ids))
    return tuple((str(title), int(sent_id)) for title, sent_id in raw)


def format_paragraphs(paragraphs: Iterable[Paragraph]) -> str:
    """Format paragraphs as the shared prompt block (§6.5).

    Each paragraph starts with ``[index] Title``. Sentences are labeled
    ``[index.sentence_index]`` so the reasoner can cite them. Original
    paragraph indices are kept when a filtered subset is formatted.
    """
    blocks: list[str] = []
    for paragraph in paragraphs:
        lines = [f"[{paragraph.index}] {paragraph.title}"]
        for sentence_index, sentence in enumerate(paragraph.sentences):
            text = sentence.strip()
            lines.append(f"[{paragraph.index}.{sentence_index}] {text}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_example(example: HotpotExample) -> str:
    """Format all 10 paragraphs of one example."""
    return example.format_context()
