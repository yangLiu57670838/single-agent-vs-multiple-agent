"""Code-based supervisor (no LLM): runs the custom workflow and coordinates sub-agent calls."""

from __future__ import annotations

from typing import Any, Mapping

from src.agents.multi.types import MultiAgentResult
from src.agents.multi.workflow import run_workflow
from src.dataset.hotpot import HotpotExample
from src.llm.client import LLMClient
from src.utils.io import load_multi_agent_config
from src.utils.tracing import TraceLogger


def run_multi_agent(
    example: HotpotExample,
    client: LLMClient,
    *,
    config: Mapping[str, Any] | None = None,
    tracer: TraceLogger | None = None,
) -> MultiAgentResult:
    """Answer one HotpotQA example with the code-supervised multi-agent workflow.

    The supervisor does not call a model. It filters context between stages,
    enforces the retry and token caps, and returns the latest reasoner answer.
    """
    workflow_config = dict(config or load_multi_agent_config())
    return run_workflow(example, client, workflow_config, tracer=tracer)
