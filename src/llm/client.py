"""Unified LLM client with per-call token counting, latency tracking, and cost estimation.

Every single-agent and sub-agent call goes through this wrapper. Optional
hooks sit here so later budget checks and logging can run around each call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from src.utils.env import load_env
from src.utils.io import load_experiment_config, load_pricing

Message = Mapping[str, str]


@dataclass(frozen=True)
class LLMCallRequest:
    """One outbound model call, before the provider is invoked."""

    model: str
    messages: tuple[dict[str, str], ...]
    temperature: float
    reasoning_effort: str
    max_output_tokens: int
    stage: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    """One completed model call, with usage, latency, and estimated cost."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    stage: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class LLMCallHook(Protocol):
    """Hook that can run before and after every shared client call."""

    def before_call(self, request: LLMCallRequest) -> None:
        """Run before the provider call. Raise to skip or stop the call."""

    def after_call(self, request: LLMCallRequest, response: LLMResponse) -> None:
        """Run after a successful provider call."""


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing: Mapping[str, Any],
) -> float:
    """Estimate USD from token counts and ``configs/pricing.yaml``."""
    if model not in pricing:
        raise KeyError(f"no pricing entry for model {model!r}")
    rates = pricing[model]
    input_rate = float(rates["input_per_1m"])
    output_rate = float(rates["output_per_1m"])
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


def normalize_messages(messages: str | Sequence[Message]) -> tuple[dict[str, str], ...]:
    """Accept a prompt string or a list of chat messages."""
    if isinstance(messages, str):
        return ({"role": "user", "content": messages},)
    normalized = []
    for message in messages:
        normalized.append(
            {
                "role": str(message["role"]),
                "content": str(message["content"]),
            }
        )
    if not normalized:
        raise ValueError("messages must not be empty")
    return tuple(normalized)


class LLMClient:
    """Shared OpenAI wrapper used by the single agent and every sub-agent."""

    def __init__(
        self,
        *,
        model: str,
        temperature: float,
        reasoning_effort: str,
        max_output_tokens: int,
        pricing: Mapping[str, Any],
        hooks: Sequence[LLMCallHook] | None = None,
        openai_client: Any | None = None,
    ) -> None:
        self.model = model
        self.temperature = float(temperature)
        self.reasoning_effort = str(reasoning_effort)
        self.max_output_tokens = int(max_output_tokens)
        self.pricing = pricing
        self.hooks = list(hooks or [])
        self._openai_client = openai_client

    @classmethod
    def from_config(
        cls,
        experiment_config: Mapping[str, Any] | None = None,
        pricing: Mapping[str, Any] | None = None,
        *,
        hooks: Sequence[LLMCallHook] | None = None,
        openai_client: Any | None = None,
    ) -> LLMClient:
        """Build a client from ``configs/experiment.yaml`` and pricing."""
        config = dict(experiment_config or load_experiment_config())
        price_table = pricing or load_pricing()
        return cls(
            model=str(config["model"]),
            temperature=float(config["temperature"]),
            reasoning_effort=str(config["reasoning_effort"]),
            max_output_tokens=int(config["max_output_tokens"]),
            pricing=price_table,
            hooks=hooks,
            openai_client=openai_client,
        )

    def add_hook(self, hook: LLMCallHook) -> None:
        """Register another before/after hook."""
        self.hooks.append(hook)

    def complete(
        self,
        messages: str | Sequence[Message],
        *,
        stage: str | None = None,
    ) -> LLMResponse:
        """Send one chat completion and return text plus usage metrics."""
        request = LLMCallRequest(
            model=self.model,
            messages=normalize_messages(messages),
            temperature=self.temperature,
            reasoning_effort=self.reasoning_effort,
            max_output_tokens=self.max_output_tokens,
            stage=stage,
        )
        for hook in self.hooks:
            hook.before_call(request)

        started = time.perf_counter()
        raw_response = self._create_completion(request)
        latency_ms = (time.perf_counter() - started) * 1000.0

        text = _completion_text(raw_response)
        input_tokens, output_tokens = _usage_tokens(raw_response)
        response = LLMResponse(
            text=text,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(
                self.model, input_tokens, output_tokens, self.pricing
            ),
            stage=stage,
            raw={
                "id": getattr(raw_response, "id", None),
                "model": getattr(raw_response, "model", self.model),
            },
        )
        for hook in self.hooks:
            hook.after_call(request, response)
        return response

    def _create_completion(self, request: LLMCallRequest) -> Any:
        client = self._openai_client or _default_openai_client()
        return client.chat.completions.create(
            model=request.model,
            messages=list(request.messages),
            temperature=request.temperature,
            reasoning_effort=request.reasoning_effort,
            max_completion_tokens=request.max_output_tokens,
        )


def _default_openai_client() -> Any:
    from openai import OpenAI

    load_env()
    return OpenAI()


def _completion_text(raw_response: Any) -> str:
    choices = getattr(raw_response, "choices", None) or []
    if not choices:
        raise ValueError("model response has no choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if content is None:
        return ""
    return str(content)


def _usage_tokens(raw_response: Any) -> tuple[int, int]:
    usage = getattr(raw_response, "usage", None)
    if usage is None:
        raise ValueError("model response has no usage token counts")
    input_tokens = getattr(usage, "prompt_tokens", None)
    output_tokens = getattr(usage, "completion_tokens", None)
    if input_tokens is None or output_tokens is None:
        raise ValueError("model response usage is missing prompt or completion tokens")
    return int(input_tokens), int(output_tokens)
