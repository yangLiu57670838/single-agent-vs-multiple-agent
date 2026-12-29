"""Fake OpenAI client used by unit tests. No live API calls."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeUsage:
    prompt_tokens: int
    completion_tokens: int


@dataclass
class FakeMessage:
    content: str


@dataclass
class FakeChoice:
    message: FakeMessage


@dataclass
class FakeCompletion:
    choices: list[FakeChoice]
    usage: FakeUsage
    id: str = "fake"
    model: str = "gpt-6.1-terra"


class FakeOpenAI:
    """Return queued completion texts and record the outbound requests."""

    def __init__(self, texts: list[str], *, prompt_tokens: int = 100, completion_tokens: int = 20):
        self.texts = list(texts)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[dict[str, Any]] = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any) -> FakeCompletion:
        if not self.texts:
            raise AssertionError("fake client has no remaining completions")
        self.calls.append(kwargs)
        text = self.texts.pop(0)
        return FakeCompletion(
            choices=[FakeChoice(FakeMessage(text))],
            usage=FakeUsage(self.prompt_tokens, self.completion_tokens),
        )
