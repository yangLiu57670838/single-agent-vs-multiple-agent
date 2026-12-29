"""Single-agent baseline and multi-agent custom workflow solvers."""

from src.agents.multi import MultiAgentResult, run_multi_agent
from src.agents.single import (
    SingleAgentResult,
    build_single_agent_prompt,
    run_single_agent,
)

__all__ = [
    "MultiAgentResult",
    "SingleAgentResult",
    "build_single_agent_prompt",
    "run_multi_agent",
    "run_single_agent",
]
