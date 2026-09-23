"""MLXBackend's error contract, with mlx_lm made unimportable, and the thread
every call into mlx_lm runs on, with mlx_lm replaced by a recording fake.

No model is loaded and mlx is never called: what is under test is that a
backend which cannot run reports it as BackendError, which is the one thing
every caller of the protocol is written to expect, and that a backend called
from a web server's worker threads still reaches mlx_lm on a single thread.
"""

from __future__ import annotations

import sys
import threading
import types
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType, SimpleNamespace

import jinja2
import pytest

from agent.backends.base import BackendError, LLMResponse, Message
from agent.backends.mlx import TEMPLATE_DATE, MLXBackend
from agent.loop import answer_question
from eval.judge import judge
from retrieval.dense import ChunkRecord, SearchResult


@pytest.fixture
def without_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting a module to None in sys.modules makes importing it raise, which
    is what a host without Apple Silicon does on its own: mlx publishes no
    Linux or x86 wheel."""
    monkeypatch.setitem(sys.modules, "mlx_lm", None)


def test_construction_without_mlx_raises_backend_error(without_mlx: None) -> None:
    """The regression: the import sat outside the try, so a host that cannot
    run mlx got ImportError, the provider-specific exception BackendError
    exists to prevent, and which nothing written against the protocol catches."""
    with pytest.raises(BackendError):
        MLXBackend()


def test_generate_without_mlx_raises_backend_error(without_mlx: None) -> None:
    backend = MLXBackend.__new__(MLXBackend)
    backend._max_tokens = 16  # type: ignore[attr-defined]
    backend._model = backend._tokenizer = object()  # type: ignore[attr-defined]

    with pytest.raises(BackendError):
        backend.generate([Message(role="user", content="q")])


def test_the_error_says_which_model_it_failed_on(without_mlx: None) -> None:
    with pytest.raises(BackendError, match="failed to load MLX model"):
        MLXBackend("mlx-community/Some-Model-4bit")


template_variables: list[dict[str, object]] = []
generation_limits: list[object] = []


def _segment(text: str, generated: int, finish_reason: str | None = None) -> SimpleNamespace:
    """What mlx_lm's stream_generate yields: a text segment with the tokens
    generated so far, and on the last one why generation stopped."""
    return SimpleNamespace(
        text=text, finish_reason=finish_reason, prompt_tokens=187, generation_tokens=generated
    )


# The segments the stand-in streams for every generation.
stream: list[SimpleNamespace] = []


@pytest.fixture
def mlx_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """A stand-in for mlx_lm that records which thread each call runs on."""
    calls: list[tuple[str, str]] = []
    template_variables.clear()
    generation_limits.clear()
    stream[:] = [_segment("an ", 1), _segment("answer", 2), _segment("", 3, "stop")]

    def record(what: str) -> None:
        calls.append((what, threading.current_thread().name))

    class _Tokenizer:
        def apply_chat_template(
            self, chat: object, add_generation_prompt: bool, **variables: object
        ) -> str:
            record("template")
            template_variables.append(variables)
            return "prompt"

    def load(model_name: str) -> tuple[object, _Tokenizer]:
        record("load")
        return object(), _Tokenizer()

    def stream_generate(
        model: object, tokenizer: object, **kwargs: object
    ) -> Iterator[SimpleNamespace]:
        record("generate")
        generation_limits.append(kwargs["max_tokens"])
        yield from stream

    fake = types.ModuleType("mlx_lm")
    fake.load = load  # type: ignore[attr-defined]
    fake.stream_generate = stream_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", fake)
    return calls


def test_every_call_into_mlx_runs_on_one_thread_whichever_thread_asks(
    mlx_calls: list[tuple[str, str]],
) -> None:
    """The regression: a web server loads the model on the main thread and
    answers on a worker thread, and mlx_lm's generation stream belongs to the
    thread that imported it, so the app's first question failed with "There is
    no Stream(gpu, 1) in current thread"."""
    backend = MLXBackend()
    second = MLXBackend("mlx-community/Another-Model-4bit")
    question = [Message(role="user", content="q")]
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="server") as server:
        answers = [
            server.submit(backend.generate, question).result(),
            server.submit(second.generate, question).result(),
            backend.generate(question),
        ]

    assert [a.content for a in answers] == ["an answer"] * 3
    assert [what for what, _ in mlx_calls] == ["load", "load"] + ["template", "generate"] * 3
    threads = {thread for _, thread in mlx_calls}
    assert len(threads) == 1
    assert threads.pop().startswith("mlx")


def test_a_failure_on_the_mlx_thread_still_reaches_the_caller_as_backend_error(
    mlx_calls: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> str:
        raise RuntimeError("There is no Stream(gpu, 1) in current thread.")

    backend = MLXBackend()
    monkeypatch.setattr(sys.modules["mlx_lm"], "stream_generate", broken)

    with pytest.raises(BackendError, match="MLX generation failed: There is no Stream"):
        backend.generate([Message(role="user", content="q")])


def test_every_prompt_carries_the_same_date_whatever_the_clock_says(
    mlx_calls: list[tuple[str, str]],
) -> None:
    """The regression: the template read the clock, so the same question got a
    different prompt, and sometimes a different answer, on a different day."""
    backend = MLXBackend()

    backend.generate([Message(role="user", content="q")])
    backend.generate([Message(role="user", content="q")])

    assert template_variables == [{"date_string": TEMPLATE_DATE}] * 2


QUESTION = [Message(role="user", content="Which proposal introduced typed throws?")]
TOOL = {
    "type": "function",
    "function": {
        "name": "get_proposal",
        "description": "Look up proposals by number.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def test_answer_and_judge_calls_give_the_template_nothing_but_the_date(
    mlx_calls: list[tuple[str, str]],
) -> None:
    """With no tools the template renders exactly the prompt every published
    figure was measured on."""
    chunk = ChunkRecord(
        se_number=413,
        filename="0413-typed-throws.md",
        title="Typed throws",
        section="Introduction",
        chunk_index=0,
        text="Typed throws.",
    )

    class _Retriever:
        def search(self, query: str, k: int) -> list[SearchResult]:
            return [SearchResult(chunk=chunk, score=1.0)]

    backend = MLXBackend()
    answer = answer_question("q", _Retriever(), backend)
    judge(backend, "q", answer.answer, [chunk], "sketch", [413])

    assert template_variables == [{"date_string": TEMPLATE_DATE}] * 2


@pytest.mark.parametrize("in_user_message", [True, False])
def test_tools_and_where_they_go_reach_the_template_only_when_given(
    mlx_calls: list[tuple[str, str]], in_user_message: bool
) -> None:
    backend = MLXBackend()

    backend.generate(QUESTION, tools=[TOOL], tools_in_user_message=in_user_message)
    backend.generate(QUESTION, tools_in_user_message=in_user_message)

    assert template_variables == [
        {"date_string": TEMPLATE_DATE, "tools": [TOOL], "tools_in_user_message": in_user_message},
        {"date_string": TEMPLATE_DATE},
    ]


def test_an_empty_tools_list_is_refused_before_anything_is_rendered(
    mlx_calls: list[tuple[str, str]],
) -> None:
    """Llama 3.2's template tests `tools is not none`, so [] would render the
    tool-calling preamble with no tool in it."""
    backend = MLXBackend()

    with pytest.raises(ValueError, match="pass None for no tools"):
        backend.generate(QUESTION, tools=[])

    assert template_variables == []


@pytest.mark.parametrize("max_tokens", [0, -1])
def test_a_limit_below_one_token_is_refused(
    mlx_calls: list[tuple[str, str]], max_tokens: int
) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        MLXBackend().generate(QUESTION, max_tokens=max_tokens)


def test_a_call_can_bound_its_own_length_without_changing_the_backends(
    mlx_calls: list[tuple[str, str]],
) -> None:
    backend = MLXBackend(max_tokens=512)

    backend.generate(QUESTION, tools=[TOOL], max_tokens=96)
    backend.generate(QUESTION)

    assert generation_limits == [96, 512]


def test_the_response_says_why_generation_stopped_and_what_it_cost(
    mlx_calls: list[tuple[str, str]],
) -> None:
    backend = MLXBackend()
    finished = backend.generate(QUESTION)
    stream[:] = [_segment('{"name": "get_', 1), _segment("proposal", 2, "length")]

    cut = backend.generate(QUESTION, max_tokens=2)

    assert finished == LLMResponse(
        content="an answer", finish_reason="stop", prompt_tokens=187, generation_tokens=3
    )
    assert cut == LLMResponse(
        content='{"name": "get_proposal',
        finish_reason="length",
        prompt_tokens=187,
        generation_tokens=2,
    )


def test_a_chat_the_template_cannot_render_is_a_backend_error(
    mlx_calls: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Llama 3.2 template raises TemplateError for two tool calls in one
    assistant turn."""

    def refuse(*args: object, **kwargs: object) -> str:
        raise jinja2.TemplateError("This model only supports single tool-calls at once!")

    backend = MLXBackend()
    monkeypatch.setattr(backend._tokenizer, "apply_chat_template", refuse)  # type: ignore[attr-defined]

    with pytest.raises(BackendError, match="single tool-calls"):
        backend.generate(QUESTION, tools=[TOOL])


def test_a_frozen_tool_spec_reaches_the_template_as_the_plain_json_it_renders(
    mlx_calls: list[tuple[str, str]],
) -> None:
    """transformers renders a tool only if it is a dict."""
    frozen = MappingProxyType(
        {"type": "function", "function": MappingProxyType({"name": "get_proposal"})}
    )

    MLXBackend().generate(QUESTION, tools=(frozen,))

    tools = template_variables[0]["tools"]
    assert tools == [{"type": "function", "function": {"name": "get_proposal"}}]
    assert type(tools[0]) is dict and type(tools[0]["function"]) is dict  # type: ignore[index]


def test_a_tool_spec_that_is_not_json_is_refused_before_anything_is_rendered(
    mlx_calls: list[tuple[str, str]],
) -> None:
    with pytest.raises(ValueError, match="a tool spec must be JSON"):
        MLXBackend().generate(QUESTION, tools=[{"name": "get_proposal", "enum": {1, 2}}])

    assert template_variables == []
