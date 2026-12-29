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

    Markdown fences are stripped. The first JSON object is used so a live
    model can still be scored if it adds a short wrapper around the payload.
    """
    stripped = str(text).strip()
    if not stripped:
        raise ValueError("completion text is empty")
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    decoder = json.JSONDecoder()
    start = stripped.find("{")
    if start < 0:
        raise ValueError("completion is not valid JSON: no object found")
    try:
        payload, _end = decoder.raw_decode(stripped[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(f"completion is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("completion JSON must be an object")
    return payload
