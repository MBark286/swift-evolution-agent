"""Contract for LLM backends: turn a list of chat messages into a text response.

Every backend must raise BackendError, never a bare provider-specific
exception, so callers can retry or abstain without depending on which
backend is wired in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class BackendError(Exception):
    """Raised by any LLMBackend implementation on a call it cannot complete."""


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class LLMResponse:
    content: str


class LLMBackend(Protocol):
    def generate(self, messages: list[Message]) -> LLMResponse:
        """Return a response for the given message history.

        Raises BackendError if the backend cannot produce a response.
        """
        ...
