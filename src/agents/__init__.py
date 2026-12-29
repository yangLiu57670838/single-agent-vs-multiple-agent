"""Single-agent baseline and multi-agent custom workflow solvers."""

from src.agents.single import (
    SingleAgentResult,
    build_single_agent_prompt,
    run_single_agent,
)

__all__ = [
    "SingleAgentResult",
    "build_single_agent_prompt",
    "run_single_agent",
]
