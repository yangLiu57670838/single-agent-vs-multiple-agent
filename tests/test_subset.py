"""Tests for saved-subset example selection."""

import pytest

from src.dataset.hotpot import HotpotExample, Paragraph, select_examples
from src.utils.io import load_subset_ids


def _example(example_id: str) -> HotpotExample:
    return HotpotExample(
        id=example_id,
        question="q",
        answer="a",
        type="bridge",
        level="easy",
        paragraphs=(Paragraph(0, "Title", ("Sentence.",)),),
        supporting_facts=(("Title", 0),),
    )


def test_select_examples_keeps_saved_id_order() -> None:
    examples = [_example("b"), _example("a"), _example("c")]
    selected = select_examples(examples, ["c", "a"])
    assert [example.id for example in selected] == ["c", "a"]


def test_select_examples_raises_on_missing_id() -> None:
    with pytest.raises(KeyError, match="not found"):
        select_examples([_example("a")], ["a", "missing"])


def test_saved_smoke_ids_are_nested_in_report_ids() -> None:
    smoke = load_subset_ids("data/subsets/validation_50.json")
    report = load_subset_ids("data/subsets/validation_1000.json")
    assert len(smoke) == 50
    assert len(report) == 1000
    assert smoke == report[:50]
