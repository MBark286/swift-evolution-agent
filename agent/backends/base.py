"""Contract for LLM backends: turn a list of chat messages into a text response.

Every backend must raise BackendError, never a bare provider-specific
exception, so callers can retry or abstain without depending on which
backend is wired in.

generate() takes, besides the messages:
- `tools`, the function specs a model may call, in the JSON Schema shape a
  chat template renders. None means the prompt carries no tools at all, and
  is what every answer and judge call passes. An empty sequence raises
  ValueError: Llama 3.2's template tests whether tools were given, not
  whether any were, so [] would still render the tool-calling preamble. So
  does a spec that is not JSON, and every spec reaches the backend as plain
  dicts and lists: transformers renders only a dict as a tool, so a frozen
  mapping would pass a fake backend and fail on the real one.
- `tools_in_user_message`, where that template renders them: in the first
  user turn, its default, or in the system turn. Ignored without tools.
- `max_tokens`, a bound on this call only; None keeps the backend's own.
  Below 1 raises ValueError.

The response says why generation stopped. "length" means it was cut at
max_tokens, so the text is not a complete answer or a complete tool call.
Token counts are None when a backend cannot tell.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

type FinishReason = Literal["stop", "length"]


class BackendError(Exception):
    """Raised by any LLMBackend implementation on a call it cannot complete."""


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class LLMResponse:
    content: str
    finish_reason: FinishReason = "stop"
    prompt_tokens: int | None = None
    generation_tokens: int | None = None


def _as_json(spec: Mapping[str, object]) -> dict[str, object]:
    try:
        plain: dict[str, object] = json.loads(json.dumps(spec, default=_as_mapping))
    except (TypeError, ValueError) as e:
        raise ValueError(f"a tool spec must be JSON: {e}") from e
    return plain


def _as_mapping(value: object) -> dict[object, object]:
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"{type(value).__name__} is not JSON")


def checked_tools(
    tools: Sequence[Mapping[str, object]] | None,
) -> list[dict[str, object]] | None:
    """`tools` as plain JSON dicts, or None; ValueError for an empty sequence
    or a spec that is not JSON."""
    if tools is None:
        return None
    if not tools:
        raise ValueError("an empty tools list still renders tool calling; pass None for no tools")
    return [_as_json(spec) for spec in tools]


def checked_max_tokens(max_tokens: int | None) -> int | None:
    """`max_tokens` unchanged; ValueError below 1."""
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be at least 1, not {max_tokens}")
    return max_tokens


class LLMBackend(Protocol):
    def generate(
        self,
        messages: list[Message],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        tools_in_user_message: bool = True,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Return a response for the given message history.

        Raises BackendError if the backend cannot produce a response, and
        ValueError for an empty `tools` or a `max_tokens` below 1.
        """
        ...
