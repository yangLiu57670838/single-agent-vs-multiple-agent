"""Parse model outputs into the short answer used for EM / F1 scoring."""

from __future__ import annotations

import json
import re
from typing import Any

_FINAL_ANSWER = re.compile(r"(?im)^\s*FINAL ANSWER:\s*(.+?)\s*$")


def parse_final_answer(text: str) -> str:
    """Return the last ``FINAL ANSWER:`` line from a completion.

    The single-agent prompt requires this line. Scoring uses the extracted
    phrase, not the surrounding reasoning.
    """
    if text is None:
        raise ValueError("completion text is missing")
    matches = list(_FINAL_ANSWER.finditer(str(text)))
    if not matches:
        raise ValueError("completion has no FINAL ANSWER line")
    answer = matches[-1].group(1).strip()
    if not answer:
        raise ValueError("FINAL ANSWER line is empty")
    return answer


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse one JSON object from a sub-agent completion.

    Extra text around the object is rejected so a stage cannot hide a second
    payload after the required JSON.
    """
    stripped = str(text).strip()
    if not stripped:
        raise ValueError("completion text is empty")
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"completion is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("completion JSON must be an object")
    return payload
