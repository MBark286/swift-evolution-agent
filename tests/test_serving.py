"""The local app, with FakeBackend and a scripted retriever: no model, no network."""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import socket
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

import agent.backends
import retrieval.embeddings
import retrieval.rerank
import serving.app
from agent.backends.base import BackendError, LLMResponse, Message
from agent.backends.fake import FakeBackend
from eval.judge import check_citations
from retrieval.dense import ChunkRecord, embedding_text, load_chunk_records
from retrieval.embeddings import FakeEmbedder, FastEmbedEmbedder
from retrieval.rerank import FakeReranker
from retrieval.vectors import default_path, save_vectors
from serving.app import MAX_QUESTION_CHARS, create_app, main

TEMPLATE = Path(__file__).parent.parent / "serving" / "templates" / "index.html"
LOCAL = "http://127.0.0.1:8000"


def _record(se_number: int, section: str, text: str) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename=f"{se_number:04d}-x.md",
        title=f"Proposal {se_number}",
        section=section,
        chunk_index=0,
        text=text,
        status="implemented",
        swift_version="5.5",
    )


@dataclass(frozen=True)
class _Hit:
    chunk: ChunkRecord
    score: float


class _ScriptedRetriever:
    def __init__(self, hits: list[_Hit]) -> None:
        self._hits = hits
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, k: int) -> list[_Hit]:
        self.queries.append((query, k))
        return self._hits[:k]


ACTORS = _Hit(_record(306, "Actor isolation", "Actors protect their mutable state."), 7.25)
SENDABLE = _Hit(_record(302, "Motivation", "Sendable marks values safe to share."), 3.5)


def _client(hits: list[_Hit], answer: str, k: int = 5) -> tuple[TestClient, _ScriptedRetriever]:
    retriever = _ScriptedRetriever(hits)
    app = create_app(retriever, FakeBackend([answer]), model="fake model", corpus="2 chunks", k=k)
    return TestClient(app, base_url=LOCAL), retriever


def _ask(hits: list[_Hit], answer: str) -> dict[str, Any]:
    client, _ = _client(hits, answer)
    body: dict[str, Any] = client.post("/ask", json={"question": "q"}).json()
    return body


def _citations(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [s["citation"] for s in body["segments"] if s["citation"]]


def test_an_answer_comes_back_with_its_citations_resolved_to_the_chunks_it_read() -> None:
    answer = (
        'Actors isolate their state [SE-0306, "Actor isolation"], '
        'and Sendable values may cross them [SE-0302, "Motivation"].'
    )
    client, retriever = _client([ACTORS, SENDABLE], answer)

    body = client.post("/ask", json={"question": "  How do actors protect state?  "}).json()

    assert retriever.queries == [("How do actors protect state?", 5)]
    assert body["question"] == "How do actors protect state?"
    assert body["answer"] == answer
    assert "".join(s["text"] for s in body["segments"]) == answer
    assert _citations(body) == [
        {"se_number": 306, "section": "Actor isolation", "chunk_rank": 1},
        {"se_number": 302, "section": "Motivation", "chunk_rank": 2},
    ]
    assert [(c["rank"], c["se_number"], c["score"], c["cited"]) for c in body["chunks"]] == [
        (1, 306, 7.25, True),
        (2, 302, 3.5, True),
    ]
    assert body["chunks"][0]["text"] == "Actors protect their mutable state."
    assert body["abstention"] == {"abstained": False}
    assert body["model"] == "fake model"


def test_an_abstention_is_reported_as_one() -> None:
    body = _ask([ACTORS], "I don't know. The excerpts do not say when this changed.")

    assert body["abstention"] == {"abstained": True}
    assert [c["cited"] for c in body["chunks"]] == [False]


def test_an_abstention_that_cites_what_the_excerpt_lacks_is_still_just_an_abstention() -> None:
    """The shape of a correct abstention on the labelled set: it says it does
    not know and cites the excerpt it read to say what is missing, as the
    system prompt asks. Nothing about it says it answered anyway."""
    answer = (
        'I don\'t know. The excerpt [SE-0306, "Actor isolation"] discusses how actors '
        "protect their state, but it does not give the overhead of a hop."
    )

    body = _ask([ACTORS], answer)

    assert body["abstention"] == {"abstained": True}
    assert _citations(body) == [{"se_number": 306, "section": "Actor isolation", "chunk_rank": 1}]


def test_answering_and_then_saying_i_dont_know_is_an_abstention() -> None:
    answer = 'Actors isolate state [SE-0306, "Actor isolation"]. Beyond that, I don\'t know.'

    assert _ask([ACTORS], answer)["abstention"] == {"abstained": True}


def test_an_empty_retrieval_still_answers_with_no_chunks() -> None:
    client, _ = _client([], "I don't know.")

    response = client.post("/ask", json={"question": "What is the capital of France?"})

    assert response.status_code == 200
    body = response.json()
    assert body["chunks"] == []
    assert body["segments"] == [
        {"text": "I don't know.", "citation": None, "code": False, "block": 0}
    ]
    assert body["citations"] == []
    assert body["abstention"]["abstained"] is True


def test_a_citation_to_a_proposal_that_was_never_retrieved_points_at_nothing() -> None:
    body = _ask([ACTORS], 'Typed throws arrived in [SE-0413, "Introduction"].')

    assert _citations(body) == [{"se_number": 413, "section": "Introduction", "chunk_rank": None}]
    assert body["chunks"][0]["cited"] is False


def test_a_citation_prefers_the_chunk_of_its_own_section() -> None:
    intro = _Hit(_record(306, "Introduction", "Actors are reference types."), 5.0)

    body = _ask([intro, ACTORS], 'See [SE-0306, "Actor isolation"].')

    assert _citations(body)[0]["chunk_rank"] == 2
    assert [c["cited"] for c in body["chunks"]] == [False, True]


def test_a_citation_of_a_preamble_matches_it_by_the_label_the_model_was_shown() -> None:
    """A preamble chunk has no section, and the model sees it labelled
    "Introduction"; a citation copied from that label is a citation of it."""
    preamble = _Hit(_record(306, "", "Actors are a new kind of type."), 5.0)

    body = _ask([ACTORS, preamble], 'See [SE-0306, "Introduction"].')

    assert _citations(body)[0]["chunk_rank"] == 2
    assert [(c["section"], c["cited"]) for c in body["chunks"]] == [
        ("Actor isolation", False),
        ("Introduction", True),
    ]


def test_a_citation_to_another_section_of_a_retrieved_proposal_points_at_that_proposal() -> None:
    body = _ask([ACTORS], 'See [SE-0306, "Detailed design"].')

    assert _citations(body)[0]["chunk_rank"] == 1


def _display(body: dict[str, Any]) -> list[tuple[str, bool, int]]:
    return [(s["text"], s["code"], s["block"]) for s in body["segments"]]


def test_fenced_code_comes_back_as_code_without_its_fences() -> None:
    answer = (
        'Use a key path [SE-0249, "Motivation"]:\n'
        "```swift\n"
        "let counts = words.map(\\.count)\n"
        "```\n"
        "\n"
        "That is all."
    )

    body = _ask([ACTORS], answer)

    assert _display(body) == [
        ("Use a key path ", False, 0),
        ('[SE-0249, "Motivation"]', False, 0),
        (":", False, 0),
        ("let counts = words.map(\\.count)", True, 1),
        ("That is all.", False, 2),
    ]


def test_a_code_block_cut_off_by_the_token_limit_runs_to_the_end() -> None:
    body = _ask([ACTORS], "Like this:\n```swift\nactor Counter {\n    var value = 0")

    assert _display(body) == [
        ("Like this:", False, 0),
        ("actor Counter {\n    var value = 0", True, 1),
    ]


def test_a_citation_inside_code_is_counted_as_the_judge_counts_it() -> None:
    """The page and eval.judge read citations out of the same whole answer, so
    a citation in a code comment to a proposal nobody retrieved cannot be
    hidden by the display splitting code from prose."""
    answer = (
        'Actors isolate state [SE-0306, "Actor isolation"]:\n'
        "```swift\n"
        '// typed throws, per [SE-0413, "Introduction"]\n'
        "func f() throws(E) {}\n"
        "```"
    )

    body = _ask([ACTORS], answer)

    assert body["citations"] == [
        {"se_number": 306, "section": "Actor isolation", "chunk_rank": 1},
        {"se_number": 413, "section": "Introduction", "chunk_rank": None},
    ]
    assert check_citations(answer, [ACTORS.chunk]) is False
    assert [(s["citation"]["se_number"], s["code"]) for s in body["segments"] if s["citation"]] == [
        (306, False),
        (413, True),
    ]


def test_a_citation_on_a_fence_line_is_still_counted() -> None:
    body = _ask([ACTORS], '```swift [SE-0413, "Introduction"]\nlet x = 1\n```')

    assert body["citations"] == [{"se_number": 413, "section": "Introduction", "chunk_rank": None}]
    assert _display(body) == [("let x = 1", True, 0)]


def test_a_line_that_starts_with_inline_code_is_prose() -> None:
    answer = '```let x = 1``` declares a constant [SE-0306, "Actor isolation"].'

    body = _ask([ACTORS], answer)

    assert [(code, block) for _, code, block in _display(body)] == [(False, 0)] * 3
    assert "".join(text for text, _, _ in _display(body)) == answer


def test_a_block_closes_only_on_a_fence_at_least_as_long_as_its_opening() -> None:
    answer = "````markdown\n```swift\nlet x = 1\n```\n````\nAfter."

    assert _display(_ask([ACTORS], answer)) == [
        ("```swift\nlet x = 1\n```", True, 0),
        ("After.", False, 1),
    ]


def test_prose_on_either_side_of_an_empty_block_stays_two_paragraphs() -> None:
    assert _display(_ask([ACTORS], "A.\n```\n```\nB.")) == [("A.", False, 0), ("B.", False, 1)]


def test_windows_line_endings_do_not_leak_into_the_display() -> None:
    body = _ask([ACTORS], "Like this:\r\n```swift\r\nlet x = 1\r\n```\r\nDone.")

    assert _display(body) == [("Like this:", False, 0), ("let x = 1", True, 1), ("Done.", False, 2)]


def test_k_is_passed_to_the_retriever() -> None:
    client, retriever = _client([ACTORS, SENDABLE], "ok", k=1)

    body = client.post("/ask", json={"question": "q"}).json()

    assert retriever.queries == [("q", 1)]
    assert len(body["chunks"]) == 1


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": ""}, {"question": "   \n "}, {"question": "x" * (MAX_QUESTION_CHARS + 1)}],
)
def test_a_missing_blank_or_oversized_question_is_refused_before_anything_runs(
    payload: dict[str, str],
) -> None:
    client, retriever = _client([ACTORS], "never generated")

    response = client.post("/ask", json=payload)

    assert response.status_code == 422
    assert retriever.queries == []


def test_a_model_failure_is_a_503_that_says_so() -> None:
    class _Failing:
        def generate(self, messages: list[Message]) -> LLMResponse:
            raise BackendError("Metal device unavailable")

    app = create_app(_ScriptedRetriever([ACTORS]), _Failing(), model="fake model")

    response = TestClient(app, base_url=LOCAL).post("/ask", json={"question": "q"})

    assert response.status_code == 503
    assert response.json() == {"detail": "The model could not answer: Metal device unavailable"}


def test_the_response_says_where_the_seconds_went(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(serving.app, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    class _SlowRetriever(_ScriptedRetriever):
        def search(self, query: str, k: int) -> list[_Hit]:
            clock.now += 2.0
            return super().search(query, k)

    class _SlowBackend(FakeBackend):
        def generate(self, messages: list[Message]) -> LLMResponse:
            clock.now += 5.0
            return super().generate(messages)

    app = create_app(_SlowRetriever([ACTORS]), _SlowBackend(["ok"]), model="fake model")

    body = TestClient(app, base_url=LOCAL).post("/ask", json={"question": "q"}).json()

    assert (body["retrieval_seconds"], body["generation_seconds"]) == (2.0, 5.0)


def test_questions_are_answered_one_at_a_time() -> None:
    """The first question holds the model until the second has arrived or
    300 ms have passed, so without the lock two generations overlap, and with
    it the second only starts after the first has returned."""

    class _Overlap:
        def __init__(self) -> None:
            self.guard = threading.Lock()
            self.inside = 0
            self.most = 0
            self.second_arrived = threading.Event()
            self.calls = 0

        def generate(self, messages: list[Message]) -> LLMResponse:
            with self.guard:
                self.calls += 1
                first = self.calls == 1
                self.inside += 1
                self.most = max(self.most, self.inside)
                if not first:
                    self.second_arrived.set()
            if first:
                self.second_arrived.wait(0.3)
            with self.guard:
                self.inside -= 1
            return LLMResponse(content="ok")

    backend = _Overlap()
    client = TestClient(
        create_app(_ScriptedRetriever([ACTORS]), backend, model="m"), base_url=LOCAL
    )
    threads = [
        threading.Thread(target=client.post, args=("/ask",), kwargs={"json": {"question": "q"}})
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert backend.calls == 2
    assert backend.most == 1


def test_a_request_for_another_host_is_refused() -> None:
    """A page on attacker.example that rebinds its name to 127.0.0.1 reaches
    this port as same-origin, but its requests still say attacker.example."""
    client, retriever = _client([ACTORS], "never generated")

    response = client.post(
        "/ask", json={"question": "q"}, headers={"Host": "attacker.example:8000"}
    )

    assert response.status_code == 400
    assert retriever.queries == []
    assert client.get("/", headers={"Host": "localhost:8000"}).status_code == 200


def test_the_page_names_the_model_and_the_corpus_and_escapes_them() -> None:
    app = create_app(
        _ScriptedRetriever([]), FakeBackend(), model="<b>model</b>", corpus="3 chunks", k=4
    )

    response = TestClient(app, base_url=LOCAL).get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "&lt;b&gt;model&lt;/b&gt;" in response.text
    assert "<b>model</b>" not in response.text
    assert "3 chunks" in response.text
    assert "top 4" in response.text


def test_the_page_only_runs_its_own_script_and_only_talks_to_this_app() -> None:
    app = create_app(_ScriptedRetriever([]), FakeBackend(), model="m")
    client = TestClient(app, base_url=LOCAL)

    first, second = client.get("/"), client.get("/")

    policy = first.headers["content-security-policy"]
    directives = dict(d.strip().split(" ", 1) for d in policy.split(";"))
    [nonce] = re.findall(r"'nonce-([^']+)'", directives["script-src"])
    assert directives == {
        "default-src": "'none'",
        "script-src": f"'nonce-{nonce}'",
        "style-src": f"'nonce-{nonce}'",
        "connect-src": "'self'",
        "base-uri": "'none'",
        "form-action": "'none'",
        "frame-ancestors": "'none'",
        "require-trusted-types-for": "'script'",
        "trusted-types": "'none'",
    }
    assert f'<script nonce="{nonce}">' in first.text
    assert f'<style nonce="{nonce}">' in first.text
    assert nonce not in second.headers["content-security-policy"]


def test_the_page_never_parses_what_it_shows_as_html() -> None:
    """Chunk text is corpus text and the answer is model output: both are
    untrusted. The policy above makes the browser refuse most ways of running
    them; this keeps the page from reaching for any of them in the first
    place, which also covers browsers without Trusted Types."""
    page = TEMPLATE.read_text(encoding="utf-8")
    sinks = (
        r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|createContextualFragment"
        r"|DOMParser|parseFromString|setHTMLUnsafe|parseHTMLUnsafe|srcdoc|\beval\s*\("
        r"|\bFunction\s*\(|set(?:Timeout|Interval)\s*\(\s*[\"']|\|\s*safe\b|autoescape\s+false"
    )

    assert not re.search(sinks, page)
    assert re.findall(r"\.href\s*=.*", page) == ['.href = "#chunk-" + citation.chunk_rank;']
    assert set(re.findall(r"setAttribute\(([^,]+),", page)) == {
        '"aria-hidden"',
        '"aria-label"',
        '"role"',
    }


def _chunk_file(tmp_path: Path, n: int = 1) -> Path:
    path = tmp_path / "chunks.jsonl"
    rows = [
        {
            "se_number": i,
            "filename": f"{i:04d}-x.md",
            "title": f"Proposal {i}",
            "section": "Introduction",
            "chunk_index": 0,
            "text": f"text of proposal {i}",
        }
        for i in range(1, n + 1)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def no_real_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test that reaches main() gets models that fail the test on load
    and a server that fails it on start, so a refusal that stops refusing
    fails here instead of loading real models and serving forever."""

    class _NoEmbedder(FastEmbedEmbedder):
        def __init__(self) -> None:
            raise AssertionError("startup loaded the embedding model")

    def _no_model(*args: object, **kwargs: object) -> None:
        raise AssertionError("startup loaded a model")

    def _no_server(self: uvicorn.Server, sockets: object = None) -> None:
        raise AssertionError("startup started serving")

    monkeypatch.setattr(retrieval.embeddings, "FastEmbedEmbedder", _NoEmbedder)
    monkeypatch.setattr(retrieval.rerank, "CrossEncoderReranker", _no_model)
    monkeypatch.setattr(agent.backends, "MLXBackend", _no_model)
    monkeypatch.setattr(uvicorn.Server, "run", _no_server)


def test_startup_without_a_chunk_index_names_the_commands_that_build_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "chunks.jsonl"

    assert main(["--chunks", str(missing), "--port", "0"]) == 2

    err = capsys.readouterr().err
    assert f"python -m ingest.build_index proposals {missing}" in err


def test_startup_without_vectors_names_the_command_that_computes_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks = _chunk_file(tmp_path)

    assert main(["--chunks", str(chunks), "--port", "0"]) == 2

    err = capsys.readouterr().err
    assert "does not exist" in err
    assert f"python -m ingest.embed {chunks}" in err


def test_startup_refuses_vectors_computed_from_other_chunks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks = _chunk_file(tmp_path)
    stale = tmp_path / "stale.npz"
    save_vectors(
        stale,
        np.zeros((1, FastEmbedEmbedder.DIMENSION), dtype=np.float32),
        ["some other chunk text"],
        FastEmbedEmbedder.MODEL_NAME,
    )

    assert main(["--chunks", str(chunks), "--vectors", str(stale), "--port", "0"]) == 2

    err = capsys.readouterr().err
    assert "different chunk texts" in err
    assert f"python -m ingest.embed {chunks} --out {stale}" in err


def test_startup_on_a_port_already_in_use_fails_before_loading_any_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    chunks = _chunk_file(tmp_path)
    [record] = load_chunk_records(chunks)
    save_vectors(
        default_path(chunks),
        np.ones((1, FastEmbedEmbedder.DIMENSION), dtype=np.float32),
        [embedding_text(record)],
        FastEmbedEmbedder.MODEL_NAME,
    )
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]

        assert main(["--chunks", str(chunks), "--port", str(port)]) == 2

    assert f"Cannot listen on 127.0.0.1:{port}" in capsys.readouterr().err


class _Embeds(FakeEmbedder):
    """Reproduces a fixed geometry for the corpus and records every passage it
    is asked to embed."""

    MODEL_NAME = FastEmbedEmbedder.MODEL_NAME
    DIMENSION = 4
    geometry: dict[str, list[float]] = {}
    embedded: list[list[str]] = []

    def __init__(self) -> None:
        super().__init__({**self.geometry, "q": [1.0, 0.0, 0.0, 0.0]}, dimension=4)

    def embed(self, texts: list[str]) -> list[list[float]]:
        type(self).embedded.append(texts)
        return super().embed(texts)


@pytest.fixture
def five_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    chunks = _chunk_file(tmp_path, n=5)
    texts = [embedding_text(r) for r in load_chunk_records(chunks)]
    geometry = {text: [1.0, float(i), 0.5, -1.0] for i, text in enumerate(texts)}
    save_vectors(
        default_path(chunks),
        np.array(list(geometry.values()), dtype=np.float32),
        texts,
        FastEmbedEmbedder.MODEL_NAME,
    )
    monkeypatch.setattr(_Embeds, "geometry", geometry)
    monkeypatch.setattr(_Embeds, "embedded", [])
    monkeypatch.setattr(retrieval.embeddings, "FastEmbedEmbedder", _Embeds)
    yield chunks


def test_startup_builds_the_index_from_the_saved_vectors_and_serves(
    five_chunks: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The whole startup path with every model replaced. The only passages the
    embedder is asked for are the three the spot check re-embeds, first,
    middle and last; building the index from the corpus would ask for all
    five."""

    class _Backend(FakeBackend):
        MODEL_NAME = "mlx-community/Some-Model-4bit"

        def __init__(self, model_name: str | None = None) -> None:
            super().__init__(['It does [SE-0001, "Introduction"].'])

    served: dict[str, Any] = {}

    def _serve(self: uvicorn.Server, sockets: list[socket.socket]) -> None:
        served.update(app=self.config.app, address=sockets[0].getsockname())
        self.started = True

    monkeypatch.setattr(retrieval.rerank, "CrossEncoderReranker", lambda: FakeReranker({}))
    monkeypatch.setattr(agent.backends, "MLXBackend", _Backend)
    monkeypatch.setattr(uvicorn.Server, "run", _serve)
    texts = [embedding_text(r) for r in load_chunk_records(five_chunks)]

    assert main(["--chunks", str(five_chunks), "--port", "0"]) == 0

    assert _Embeds.embedded == [[texts[0], texts[2], texts[4]]]
    assert served["address"][0] == "127.0.0.1"
    assert "Ready in" in capsys.readouterr().err
    app = served["app"]
    assert isinstance(app, FastAPI)
    client = TestClient(app, base_url=LOCAL)
    body = client.post("/ask", json={"question": "q"}).json()
    assert body["model"] == "Some-Model-4bit via MLX, on this Mac"
    # The query [1, 0, 0, 0] against chunk i's saved vector [1, i, 0.5, -1]
    # ranks by i, and the reranker's equal scores keep that order: reversed
    # or identical vectors would not come back in this order.
    assert [c["se_number"] for c in body["chunks"]] == [1, 2, 3, 4, 5]
    assert body["chunks"][0]["cited"] is True
    assert "5 chunks from 5 proposals" in client.get("/").text
    foreign = {"Host": "attacker.example:8000"}
    assert client.post("/ask", json={"question": "q"}, headers=foreign).status_code == 400
    assert client.get("/", headers={"Host": "localhost:8000"}).status_code == 200


def test_startup_refuses_vectors_the_embedder_in_use_does_not_reproduce(
    five_chunks: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Same model name, different weights: the name check passes, the spot check does not."""
    shifted = {text: [v[0], v[1], v[2], 5.0] for text, v in _Embeds.geometry.items()}
    monkeypatch.setattr(_Embeds, "geometry", shifted)

    assert main(["--chunks", str(five_chunks), "--port", "0"]) == 2

    err = capsys.readouterr().err
    assert "does not reproduce the saved vectors" in err
    assert f"python -m ingest.embed {five_chunks}" in err


def _serving(monkeypatch: pytest.MonkeyPatch, run: Any) -> dict[str, Any]:
    """Replaces the models and the server loop for a startup test; `run` stands
    in for uvicorn.Server.run and gets the server."""

    class _Backend(FakeBackend):
        MODEL_NAME = "mlx-community/Some-Model-4bit"

        def __init__(self, model_name: str | None = None) -> None:
            super().__init__(["ok"])

    served: dict[str, Any] = {}

    def _run(self: uvicorn.Server, sockets: list[socket.socket]) -> None:
        served["app"] = self.config.app
        run(self)

    monkeypatch.setattr(retrieval.rerank, "CrossEncoderReranker", lambda: FakeReranker({}))
    monkeypatch.setattr(agent.backends, "MLXBackend", _Backend)
    monkeypatch.setattr(uvicorn.Server, "run", _run)
    return served


def _started(server: uvicorn.Server) -> None:
    server.started = True


def test_binding_every_interface_does_not_turn_off_the_host_check(
    five_chunks: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--host 0.0.0.0 also listens on loopback, so a rebound domain must still
    be refused; a name given with --allow-host is let in. The listener is a
    loopback socket, so the suite never opens a port to the network."""
    served = _serving(monkeypatch, _started)
    monkeypatch.setattr(
        serving.app, "_listen", lambda host, port: socket.create_server(("127.0.0.1", 0))
    )

    args = ["--chunks", str(five_chunks), "--host", "0.0.0.0", "--allow-host", "mymac.local"]
    assert main(args) == 0

    client = TestClient(served["app"], base_url=LOCAL)
    for host, status in [("attacker.example", 400), ("0.0.0.0", 400), ("mymac.local", 200)]:
        assert client.get("/", headers={"Host": f"{host}:8000"}).status_code == status, host


def test_an_ipv6_host_is_refused_before_anything_loads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit:
        main(["--chunks", str(_chunk_file(tmp_path)), "--host", "::1"])

    assert exit.value.code == 2
    assert "IPv6 addresses are not supported" in capsys.readouterr().err


def test_stopping_the_app_with_ctrl_c_exits_cleanly(
    five_chunks: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _interrupted(server: uvicorn.Server) -> None:
        server.started = True
        raise KeyboardInterrupt

    _serving(monkeypatch, _interrupted)

    try:
        code = main(["--chunks", str(five_chunks), "--port", "0"])
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C escaped main() as a KeyboardInterrupt")
    assert code == 0


def test_a_server_that_never_started_is_a_failure(
    five_chunks: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serving(monkeypatch, lambda server: None)

    assert main(["--chunks", str(five_chunks), "--port", "0"]) == 1


def test_the_request_log_is_kept_when_the_app_runs_as_a_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`python -m serving.app` runs the module as __main__, and main() turns up
    only the "serving" loggers, so a logger named after the module would be
    silenced in exactly the way the README says to run the app."""
    path = Path(serving.app.__file__)
    spec = importlib.util.spec_from_file_location("__main__", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "argv", ["serving.app", "--chunks", str(tmp_path / "none.jsonl")])

    with pytest.raises(SystemExit):
        spec.loader.exec_module(module)

    assert module._log.name == "serving.app"
    assert module._log.isEnabledFor(logging.INFO)
