"""Deterministic backend used by every test; never calls a network or a model.

It answers from a script, one entry per call, repeating the last entry once
the script runs out. An entry is the text to return, a whole LLMResponse (to
script a "length" finish or token counts), or a BackendError to raise when
its turn comes. Every call is recorded in `calls`, with the tools and the
max_tokens it was given, so a test can check what a caller asked for. It
validates `tools` and `max_tokens` as every backend must (agent.backends.base).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .base import (
    BackendError,
    LLMResponse,
    Message,
    checked_max_tokens,
    checked_tools,
)


@dataclass(frozen=True)
class FakeCall:
    messages: list[Message]
    tools: list[dict[str, object]] | None
    tools_in_user_message: bool
    max_tokens: int | None


class FakeBackend:
    """Returns a fixed or scripted response, so tests never depend on model output."""

    def __init__(self, responses: Sequence[str | LLMResponse | BackendError] | None = None) -> None:
        self._responses = list(responses) if responses else ["fake response"]
        self.calls: list[FakeCall] = []

    def generate(
        self,
        messages: list[Message],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        tools_in_user_message: bool = True,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        call = FakeCall(
            messages=list(messages),
            tools=checked_tools(tools),
            tools_in_user_message=tools_in_user_message,
            max_tokens=checked_max_tokens(max_tokens),
        )
        self.calls.append(call)
        scripted = self._responses[min(len(self.calls), len(self._responses)) - 1]
        if isinstance(scripted, BackendError):
            raise scripted
        if isinstance(scripted, LLMResponse):
            return scripted
        return LLMResponse(content=scripted)
