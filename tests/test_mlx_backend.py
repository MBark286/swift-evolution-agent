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
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.backends.base import BackendError, Message
from agent.backends.mlx import TEMPLATE_DATE, MLXBackend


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


@pytest.fixture
def mlx_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """A stand-in for mlx_lm that records which thread each call runs on."""
    calls: list[tuple[str, str]] = []
    template_variables.clear()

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

    def generate(model: object, tokenizer: object, **kwargs: object) -> str:
        record("generate")
        return "an answer"

    fake = types.ModuleType("mlx_lm")
    fake.load = load  # type: ignore[attr-defined]
    fake.generate = generate  # type: ignore[attr-defined]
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
    monkeypatch.setattr(sys.modules["mlx_lm"], "generate", broken)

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
