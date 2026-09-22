"""Llama-3.2-3B-Instruct-4bit via MLX-LM: the backend this project runs on.

Requires Apple Silicon (MLX has no Linux/x86 build) and Metal GPU access -
unavailable in some sandboxed/headless environments, where even importing
mlx fails, which is why every failure here surfaces as BackendError.
Downloads the model from Hugging Face on first use (~2GB, cached under
~/.cache/huggingface afterward), then runs entirely offline.

This is the only backend that answers, and that is deliberate: the app runs
locally and the demo is a recording of it, so the model being measured and
the model being shown are the same one. An earlier plan put the demo on a
Linux host, which would have needed a second backend and a second, smaller
model, and would have meant every published figure came from a model nobody
could see running.
"""

from __future__ import annotations

from .base import BackendError, LLMResponse, Message


class MLXBackend:
    MODEL_NAME = "mlx-community/Llama-3.2-3B-Instruct-4bit"

    def __init__(self, model_name: str | None = None, max_tokens: int = 512) -> None:
        self._max_tokens = max_tokens
        try:
            # The import is inside the try because it is the most likely failure
            # of the two: mlx has no Linux or x86 build, so on any host that is
            # not Apple Silicon this raises ModuleNotFoundError. Outside the try
            # that reached the caller as an ImportError, which is precisely the
            # provider-specific exception BackendError exists to prevent, and
            # which no caller written against the protocol would catch.
            from mlx_lm import load

            # load()'s return type is a 2- or 3-tuple depending on return_config
            # (default False, so always 2 here); index rather than unpack so
            # mypy doesn't try to match both arms of that union.
            loaded = load(model_name or self.MODEL_NAME)
            self._model, self._tokenizer = loaded[0], loaded[1]
        except Exception as e:
            raise BackendError(f"failed to load MLX model: {e}") from e

    def generate(self, messages: list[Message]) -> LLMResponse:
        chat = [{"role": m.role, "content": m.content} for m in messages]
        try:
            from mlx_lm import generate as mlx_generate

            # apply_chat_template is dynamically proxied to the wrapped HF
            # tokenizer with no type stub of its own.
            prompt = self._tokenizer.apply_chat_template(  # type: ignore[no-untyped-call]
                chat, add_generation_prompt=True
            )
            text = mlx_generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=self._max_tokens,
                verbose=False,
            )
        except Exception as e:
            raise BackendError(f"MLX generation failed: {e}") from e
        return LLMResponse(content=text)
