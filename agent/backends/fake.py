"""Deterministic backend used by every test; never calls a network or a model."""

from __future__ import annotations

from .base import LLMResponse, Message


class FakeBackend:
    """Returns a fixed or scripted response, so tests never depend on model output."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = responses or ["fake response"]
        self._calls = 0

    def generate(self, messages: list[Message]) -> LLMResponse:
        response = self._responses[min(self._calls, len(self._responses) - 1)]
        self._calls += 1
        return LLMResponse(content=response)
