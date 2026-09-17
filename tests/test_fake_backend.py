"""FakeBackend must be deterministic and satisfy the LLMBackend protocol."""

from __future__ import annotations

from agent.backends import FakeBackend, LLMBackend, Message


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
