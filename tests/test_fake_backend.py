"""FakeBackend must be deterministic and satisfy the LLMBackend protocol."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from agent.backends import BackendError, FakeBackend, FakeCall, LLMBackend, LLMResponse, Message


def test_fake_backend_is_llm_backend() -> None:
    backend: LLMBackend = FakeBackend()
    assert backend is not None


def test_fake_backend_returns_fixed_response_by_default() -> None:
    backend = FakeBackend()
    response = backend.generate([Message(role="user", content="hello")])
    assert response.content == "fake response"


def test_fake_backend_cycles_through_scripted_responses() -> None:
    backend = FakeBackend(responses=["first", "second"])
    first = backend.generate([Message(role="user", content="a")])
    second = backend.generate([Message(role="user", content="b")])
    third = backend.generate([Message(role="user", content="c")])
    assert [first.content, second.content, third.content] == ["first", "second", "second"]


TOOL = {"type": "function", "function": {"name": "search_proposals", "parameters": {}}}


def test_every_call_is_recorded_with_what_it_asked_for() -> None:
    backend = FakeBackend()
    first = [Message(role="user", content="a")]

    backend.generate(first)
    backend.generate(first, tools=(TOOL,), tools_in_user_message=False, max_tokens=96)

    assert backend.calls == [
        FakeCall(messages=first, tools=None, tools_in_user_message=True, max_tokens=None),
        FakeCall(messages=first, tools=[TOOL], tools_in_user_message=False, max_tokens=96),
    ]


def test_a_scripted_error_is_raised_when_its_turn_comes() -> None:
    backend = FakeBackend(["first", BackendError("Metal device unavailable"), "third"])
    question = [Message(role="user", content="q")]

    assert backend.generate(question).content == "first"
    with pytest.raises(BackendError, match="Metal device unavailable"):
        backend.generate(question)
    assert backend.generate(question).content == "third"
    assert len(backend.calls) == 3


def test_a_scripted_response_can_say_it_was_cut_short() -> None:
    cut = LLMResponse(content='{"name": "get_', finish_reason="length", generation_tokens=96)
    backend = FakeBackend([cut])

    assert backend.generate([Message(role="user", content="q")]) == cut


def test_the_fake_refuses_what_every_backend_refuses() -> None:
    backend = FakeBackend()
    question = [Message(role="user", content="q")]

    with pytest.raises(ValueError, match="pass None for no tools"):
        backend.generate(question, tools=[])
    with pytest.raises(ValueError, match="at least 1"):
        backend.generate(question, max_tokens=0)


def test_the_fake_records_tools_as_the_plain_json_a_real_backend_renders() -> None:
    backend = FakeBackend()
    frozen = MappingProxyType({"type": "function", "function": MappingProxyType({"name": "x"})})

    backend.generate([Message(role="user", content="q")], tools=[frozen])

    assert backend.calls[0].tools == [{"type": "function", "function": {"name": "x"}}]
    with pytest.raises(ValueError, match="a tool spec must be JSON"):
        backend.generate([Message(role="user", content="q")], tools=[{"x": object()}])
