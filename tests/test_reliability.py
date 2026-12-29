"""Tests for hallucination and mis-citation flags."""

from src.dataset.hotpot import HotpotExample, Paragraph
from src.eval.reliability import (
    flag_hallucination,
    flag_mis_citation,
    reliability_rates,
    score_reliability,
)


def _example() -> HotpotExample:
    return HotpotExample(
        id="ex1",
        question="Were Scott Derrickson and Ed Wood of the same nationality?",
        answer="yes",
        type="comparison",
        level="easy",
        paragraphs=(
            Paragraph(0, "Scott Derrickson", ("Scott Derrickson is an American director.",)),
            Paragraph(1, "Distractor", ("This paragraph is unrelated noise.",)),
            Paragraph(2, "Ed Wood", ("Edward Davis Wood Jr. was an American filmmaker.",)),
        ),
        supporting_facts=(("Scott Derrickson", 0), ("Ed Wood", 0)),
    )


def test_grounded_answer_is_not_a_hallucination() -> None:
    example = _example()
    assert flag_hallucination("American", example.paragraphs) is False


def test_answer_absent_from_context_is_a_hallucination() -> None:
    example = _example()
    assert flag_hallucination("Chief of Protocol", example.paragraphs) is True


def test_citation_missing_from_context_is_a_hallucination() -> None:
    example = _example()
    assert (
        flag_hallucination(
            "yes",
            example.paragraphs,
            cited_sentences=["Shirley Temple was Chief of Protocol."],
        )
        is True
    )


def test_mis_citation_flags_distractor_paragraph() -> None:
    example = _example()
    assert flag_mis_citation([0, 2], example) is False
    assert flag_mis_citation([0, 1], example) is True
    assert flag_mis_citation(None, example) is None


def test_score_reliability_and_rates() -> None:
    example = _example()
    grounded = score_reliability(
        {
            "predicted_answer": "yes",
            "citations": [
                {"paragraph_index": 0, "sentence_index": 0},
                {"paragraph_index": 2, "sentence_index": 0},
            ],
        },
        example,
    )
    hallucinated = score_reliability({"predicted_answer": "Chief of Protocol"}, example)
    rates = reliability_rates([grounded, hallucinated])
    assert grounded["hallucination"] is False
    assert grounded["mis_citation"] is False
    assert hallucinated["hallucination"] is True
    assert hallucinated["mis_citation"] is None
    assert rates["hallucination_rate"] == 0.5
    assert rates["mis_citation_n"] == 1
