"""HotpotQA dataset loading and context formatting."""

from src.dataset.hotpot import (
    HotpotExample,
    Paragraph,
    format_example,
    format_paragraphs,
    load_hotpot,
)

__all__ = [
    "HotpotExample",
    "Paragraph",
    "format_example",
    "format_paragraphs",
    "load_hotpot",
]
