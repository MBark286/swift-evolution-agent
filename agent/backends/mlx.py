"""Llama-3.2-3B-Instruct-4bit via MLX-LM: the backend this project runs on.

Requires Apple Silicon (MLX has no Linux/x86 build) and Metal GPU access -
unavailable in some sandboxed/headless environments, where even importing
mlx fails, which is why every failure here surfaces as BackendError.
Downloads the model from Hugging Face on first use (~2GB, cached under
~/.cache/huggingface afterward), then runs entirely offline.

Safe to call from any thread. Every call into mlx_lm, from the import to the
last generation, runs on one thread this module owns, because mlx_lm is not
safe to call from any other: see _MLX_THREAD.

This is the only backend that answers, and that is deliberate: the app runs
locally and the demo is a recording of it, so the model being measured and
the model being shown are the same one. An earlier plan put the demo on a
Linux host, which would have needed a second backend and a second, smaller
model, and would have meant every published figure came from a model nobody
could see running.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .base import (
    BackendError,
    LLMResponse,
    Message,
    checked_max_tokens,
    checked_tools,
)

# mlx_lm creates its generation stream when it is first imported, as a stream
# local to the importing thread, and generating on any other thread fails with
# "There is no Stream(gpu, 1) in current thread" - until the importing thread
# has generated once, after which other threads happen to work. The eval
# scripts never saw it, because they do everything on the main thread. A web
# server does not: it loads the model at startup and answers on a worker
# thread, so its first question failed and so would every one after it.
#
# Leaning on the warm-up is leaning on behaviour nobody documents. Instead the
# import, every load and every generation run on this one thread, whichever
# thread asks. One per process rather than one per backend, since the stream
# is created once, by whichever thread imports mlx_lm first; and one worker,
# so calls into mlx_lm are also never concurrent.
_MLX_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


def _load(model_name: str) -> tuple[Any, Any]:
    # The import is inside the caller's try because it is the most likely
    # failure of the two: mlx has no Linux or x86 build, so on any host that is
    # not Apple Silicon this raises ModuleNotFoundError. Outside the try that
    # reached the caller as an ImportError, which is precisely the
    # provider-specific exception BackendError exists to prevent, and which no
    # caller written against the protocol would catch.
    from mlx_lm import load

    # load()'s return type is a 2- or 3-tuple depending on return_config
    # (default False, so always 2 here); index rather than unpack so mypy
    # doesn't try to match both arms of that union.
    loaded = load(model_name)
    return loaded[0], loaded[1]


# Llama 3.2's chat template writes "Today Date: <date>" into every prompt, taken
# from the clock unless the caller passes one. The date is part of the prompt,
# so the same question with the same excerpts got a different answer on a
# different day, greedy decoding notwithstanding, and no generation or judge run
# could be reproduced the next day. So the date is fixed, and it is the day the
# corpus snapshot and the published judge figures were taken: a prompt that says
# it is July 2024, the template's own fallback, sits next to excerpts from
# proposals that shipped in Swift 6.4, long after it. Templates that do not use
# the variable ignore it.
TEMPLATE_DATE = "23 Sep 2026"


def _generate(
    model: Any,
    tokenizer: Any,
    chat: list[dict[str, str]],
    max_tokens: int,
    tools: list[dict[str, object]] | None,
    tools_in_user_message: bool,
) -> LLMResponse:
    from mlx_lm import stream_generate

    # The template is given the tool variables only when there are tools, so
    # a call without them renders exactly the prompt it rendered before tools
    # existed: the answer and judge prompts, and every figure measured on them.
    variables: dict[str, object] = {"date_string": TEMPLATE_DATE}
    if tools is not None:
        variables["tools"] = tools
        variables["tools_in_user_message"] = tools_in_user_message
    prompt = tokenizer.apply_chat_template(chat, add_generation_prompt=True, **variables)
    # mlx_lm's generate() is this loop, keeping only the text. The last
    # response is the one that says why generation stopped and what it cost.
    text = ""
    last: Any = None
    for response in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens):
        text += response.text
        last = response
    if last is None:
        return LLMResponse(content=text)
    return LLMResponse(
        content=text,
        finish_reason="length" if last.finish_reason == "length" else "stop",
        prompt_tokens=last.prompt_tokens,
        generation_tokens=last.generation_tokens,
    )


class MLXBackend:
    MODEL_NAME = "mlx-community/Llama-3.2-3B-Instruct-4bit"

    def __init__(self, model_name: str | None = None, max_tokens: int = 512) -> None:
        self._max_tokens = max_tokens
        try:
            self._model, self._tokenizer = _MLX_THREAD.submit(
                _load, model_name or self.MODEL_NAME
            ).result()
        except Exception as e:
            raise BackendError(f"failed to load MLX model: {e}") from e

    def generate(
        self,
        messages: list[Message],
        *,
        tools: Sequence[Mapping[str, object]] | None = None,
        tools_in_user_message: bool = True,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        chat = [{"role": m.role, "content": m.content} for m in messages]
        tool_list = checked_tools(tools)
        limit = checked_max_tokens(max_tokens) or self._max_tokens
        try:
            # A template that cannot render the chat, such as two tool calls
            # in one assistant turn, raises jinja2's TemplateError on the MLX
            # thread and arrives here like any other failure.
            return _MLX_THREAD.submit(
                _generate,
                self._model,
                self._tokenizer,
                chat,
                limit,
                tool_list,
                tools_in_user_message,
            ).result()
        except Exception as e:
            raise BackendError(f"MLX generation failed: {e}") from e
