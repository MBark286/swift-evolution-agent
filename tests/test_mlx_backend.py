"""MLXBackend's error contract, with mlx_lm made unimportable.

No model is loaded and mlx is never called: what is under test is that a
backend which cannot run reports it as BackendError, which is the one thing
every caller of the protocol is written to expect.
"""

from __future__ import annotations

import sys

import pytest

from agent.backends.base import BackendError, Message
from agent.backends.mlx import MLXBackend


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

    with pytest.raises(BackendError):
        backend.generate([Message(role="user", content="q")])


def test_the_error_says_which_model_it_failed_on(without_mlx: None) -> None:
    with pytest.raises(BackendError, match="failed to load MLX model"):
        MLXBackend("mlx-community/Some-Model-4bit")
