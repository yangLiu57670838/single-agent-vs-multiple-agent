"""Shared sub-agent helpers: load prompts, fill payloads, and call the LLM."""

from __future__ import annotations

import re
from pathlib import Path

from src.agents.multi.types import StageCall
from src.llm.client import LLMClient
from src.utils.io import REPO_ROOT

_PLACEHOLDER = re.compile(r"\{\{[a-z0-9_]+\}\}")


def load_prompt_template(path: str | Path) -> str:
    """Load a prompt file and drop draft-comment lines."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    body = [line for line in lines if not line.startswith("#")]
    return "\n".join(body).strip() + "\n"


def fill_prompt(template: str, values: dict[str, str]) -> str:
    """Replace ``{{name}}`` placeholders and reject any leftover slots."""
    filled = template
    for key, value in values.items():
        filled = filled.replace("{{" + key + "}}", value)
    leftover = _PLACEHOLDER.findall(filled)
    if leftover:
        raise ValueError(f"prompt still has unfilled placeholders: {leftover}")
    return filled


def prompt_path(name: str) -> Path:
    """Return the repo path for one prompt file."""
    return REPO_ROOT / "prompts" / name


def call_subagent(
    client: LLMClient,
    prompt: str,
    *,
    stage: str,
) -> StageCall:
    """Send one scoped sub-agent prompt through the shared client."""
    response = client.complete(prompt, stage=stage)
    return StageCall(
        stage=stage,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        latency_ms=response.latency_ms,
        estimated_cost_usd=response.estimated_cost_usd,
        completion=response.text,
    )
