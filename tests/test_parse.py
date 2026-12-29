"""Tests for FINAL ANSWER and JSON completion parsing."""

import pytest

from src.eval.parse import parse_final_answer, parse_json_object


def test_parse_final_answer_uses_last_required_line() -> None:
    text = "Reasoning about the hops.\nFINAL ANSWER: Chief of Protocol\n"
    assert parse_final_answer(text) == "Chief of Protocol"


def test_parse_final_answer_rejects_missing_line() -> None:
    with pytest.raises(ValueError, match="FINAL ANSWER"):
        parse_final_answer("Chief of Protocol")


def test_parse_json_object_accepts_one_object() -> None:
    payload = parse_json_object('{"top_k_indices": [2, 7], "rationale": "two hops"}')
    assert payload["top_k_indices"] == [2, 7]


def test_parse_json_object_accepts_fenced_json() -> None:
    payload = parse_json_object('```json\n{"answer": "yes"}\n```')
    assert payload["answer"] == "yes"


def test_parse_json_object_rejects_missing_object() -> None:
    with pytest.raises(ValueError, match="valid JSON"):
        parse_json_object("FINAL ANSWER: yes")
