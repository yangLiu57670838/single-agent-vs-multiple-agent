"""HotpotQA dataset loading and context formatting."""

from src.dataset.hotpot import (
    HotpotExample,
    Paragraph,
    format_example,
    format_paragraphs,
    load_hotpot,
    load_hotpot_subset,
    select_examples,
)

__all__ = [
    "HotpotExample",
    "Paragraph",
    "format_example",
    "format_paragraphs",
    "load_hotpot",
    "load_hotpot_subset",
    "select_examples",
]
