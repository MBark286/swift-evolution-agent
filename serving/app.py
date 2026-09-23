"""The local app: one page and one endpoint that show the whole system at once.

Run as: python -m serving.app [--chunks chunks.jsonl] [--vectors PATH]
                              [--host 127.0.0.1] [--allow-host NAME] [--port 8000]
                              [--k 5] [--model M]

POST /ask takes {"question": "..."} and returns the answer as segments of
prose, code and citations, every chunk the model was shown with the score
that ranked it, each citation resolved to the chunk it points at or marked as
pointing at nothing retrieved, and the abstention decision. GET / is the page
that renders it.

Startup loads the chunk index and the vectors ingest.embed saved for it, and
never embeds the corpus, which takes ten minutes. It refuses to start, and
names the command that fixes it, when either file is missing, when the
vectors were computed from other chunks, or when the embedding model in use
does not reproduce them. It binds the port before loading any model, so a
port already in use fails in a second rather than after the models load.

Failure modes: a question that is blank or longer than MAX_QUESTION_CHARS is
a 422 before anything runs; a BackendError from the model is a 503 carrying
its message; anything else the retriever or the model raises is a 500. A
request whose Host header is not a name the app was started for is a 400, so
a web page cannot reach the app by rebinding its own domain to 127.0.0.1;
that holds for --host 0.0.0.0 too, where other names need --allow-host.
IPv6 addresses are refused as --host. Ctrl-C stops the app and exits 0.
Questions are answered one at a time: the model and the index are shared,
and neither is documented as safe to call from two threads at once.
"""

from __future__ import annotations

import argparse
import logging
import re
import secrets
import socket
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent.backends.base import BackendError, LLMBackend
from agent.loop import AgentAnswer, RetrievedChunk, Retriever, SearchHit, answer_question
from agent.prompts import Citation, find_citations, is_abstention
from retrieval.dense import section_label

MAX_QUESTION_CHARS = 2000
LOCAL_HOSTS = ("127.0.0.1", "localhost")

_TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")
# A fence opens with three or more backticks and an info string that holds no
# backtick, and closes with at least as many backticks and nothing after
# them, as in CommonMark; a line that merely starts with inline code is prose.
_OPEN_FENCE_RE = re.compile(r"[ \t]*(`{3,})[^`]*")
_CLOSE_FENCE_RE = re.compile(r"[ \t]*(`{3,})[ \t]*")
# Named rather than __name__, which is "__main__" under `python -m serving.app`
# and would fall outside the "serving" logger main() turns up to INFO.
_log = logging.getLogger("serving.app")


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
    ]


class CitationOut(BaseModel):
    se_number: int
    section: str
    chunk_rank: int | None
    """The retrieved chunk this citation points at, or None when its proposal
    was never retrieved: a citation the model cannot have read."""


class Segment(BaseModel):
    """A run of the answer in reading order, for display: prose, code, or one
    citation within either. Consecutive segments with the same `block` belong
    to one paragraph or one code block; fence lines are not shown at all."""

    text: str
    citation: CitationOut | None = None
    code: bool = False
    block: int = 0


class ChunkOut(BaseModel):
    rank: int
    se_number: int | None
    title: str | None
    section: str
    status: str | None
    swift_version: str | None
    score: float
    text: str
    cited: bool


class Abstention(BaseModel):
    abstained: bool
    """Whether the answer says "I don't know" (agent.prompts.is_abstention).
    Often it also cites the excerpts it read to say what they lack, which is
    what the system prompt asks for, so citations do not make it less of one."""


class AskResponse(BaseModel):
    question: str
    answer: str
    segments: list[Segment]
    citations: list[CitationOut]
    """Every citation in the answer, in order, found over the whole text the way
    eval.judge finds them, including any the display does not show as a chip."""
    chunks: list[ChunkOut]
    abstention: Abstention
    model: str
    retrieval_seconds: float
    generation_seconds: float


class _TimedRetriever:
    """Times the search, so the response can say where the seconds went."""

    def __init__(self, inner: Retriever) -> None:
        self._inner = inner
        self.seconds = 0.0

    def search(self, query: str, k: int) -> Sequence[SearchHit]:
        started = time.perf_counter()
        try:
            return list(self._inner.search(query, k))
        finally:
            self.seconds = time.perf_counter() - started


def _resolve(se_number: int, section: str, retrieved: list[RetrievedChunk]) -> int | None:
    """The 1-based rank of the chunk a citation points at: the same proposal
    and section if one was retrieved, else the same proposal, else None."""
    same_proposal = [
        rank for rank, r in enumerate(retrieved, start=1) if r.chunk.se_number == se_number
    ]
    same_section = [
        rank for rank in same_proposal if section_label(retrieved[rank - 1].chunk) == section
    ]
    candidates = same_section or same_proposal
    return candidates[0] if candidates else None


def _regions(answer: str) -> list[tuple[int, int, bool]]:
    """The answer as (start, end, is_code) spans in order, with fence lines
    left out and prose trimmed of the blank lines around a fence. An unclosed
    fence runs to the end, because generation can stop at its token limit in
    the middle of a block. An answer with no fence is one span, all of it."""
    regions: list[tuple[int, int, bool]] = []
    start, pos, fence = 0, 0, 0
    for line in answer.splitlines(keepends=True):
        bare = line.rstrip("\r\n")
        match = (_CLOSE_FENCE_RE if fence else _OPEN_FENCE_RE).fullmatch(bare)
        if match and (not fence or len(match.group(1)) >= fence):
            regions.append((start, pos, bool(fence)))
            fence = 0 if fence else len(match.group(1))
            start = pos + len(line)
        pos += len(line)
    regions.append((start, len(answer), bool(fence)))
    if len(regions) == 1:
        return regions
    trimmed = []
    for begin, end, code in regions:
        text = answer[begin:end]
        if code:
            end = begin + len(text.rstrip("\r\n"))
        else:
            begin += len(text) - len(text.lstrip("\r\n"))
            end = begin + len(answer[begin:end].rstrip("\r\n"))
        if end > begin:
            trimmed.append((begin, end, code))
    return trimmed


def build_response(
    result: AgentAnswer, model: str, retrieval_seconds: float, total: float
) -> AskResponse:
    citations: list[tuple[Citation, CitationOut]] = []
    for citation in find_citations(result.answer):
        rank = _resolve(citation.se_number, citation.section, result.retrieved)
        out = CitationOut(se_number=citation.se_number, section=citation.section, chunk_rank=rank)
        citations.append((citation, out))
    cited_ranks = {out.chunk_rank for _, out in citations if out.chunk_rank is not None}

    answer = result.answer
    segments: list[Segment] = []
    for block, (begin, end, code) in enumerate(_regions(answer)):
        cursor = begin
        for citation, out in citations:
            if citation.start < begin or citation.end > end:
                continue
            if citation.start > cursor:
                segments.append(
                    Segment(text=answer[cursor : citation.start], code=code, block=block)
                )
            segments.append(
                Segment(
                    text=answer[citation.start : citation.end], citation=out, code=code, block=block
                )
            )
            cursor = citation.end
        if cursor < end:
            segments.append(Segment(text=answer[cursor:end], code=code, block=block))

    chunks = [
        ChunkOut(
            rank=rank,
            se_number=r.chunk.se_number,
            title=r.chunk.title,
            section=section_label(r.chunk),
            status=r.chunk.status,
            swift_version=r.chunk.swift_version,
            score=r.score,
            text=r.chunk.text,
            cited=rank in cited_ranks,
        )
        for rank, r in enumerate(result.retrieved, start=1)
    ]
    return AskResponse(
        question=result.question,
        answer=result.answer,
        segments=segments,
        citations=[out for _, out in citations],
        chunks=chunks,
        abstention=Abstention(abstained=is_abstention(result.answer)),
        model=model,
        retrieval_seconds=round(retrieval_seconds, 3),
        generation_seconds=round(max(total - retrieval_seconds, 0.0), 3),
    )


def _content_security_policy(nonce: str) -> str:
    """Everything the page shows is corpus text or model output, and the page
    only ever inserts it as text. This makes the browser hold it to that: no
    script runs but the page's own, no URL is navigated to or fetched but this
    app, and where Trusted Types exist, no string can reach an HTML sink."""
    return "; ".join(
        [
            "default-src 'none'",
            f"script-src 'nonce-{nonce}'",
            f"style-src 'nonce-{nonce}'",
            "connect-src 'self'",
            "base-uri 'none'",
            "form-action 'none'",
            "frame-ancestors 'none'",
            "require-trusted-types-for 'script'",
            "trusted-types 'none'",
        ]
    )


def create_app(
    retriever: Retriever,
    backend: LLMBackend,
    *,
    model: str,
    corpus: str = "",
    k: int = 5,
    allowed_hosts: Sequence[str] = LOCAL_HOSTS,
) -> FastAPI:
    """`model` and `corpus` are labels for the page: what answers, and over what.
    `allowed_hosts` are the host names a request's Host header may carry."""
    app = FastAPI(title="swift-evolution-agent", docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def page(request: Request) -> HTMLResponse:
        nonce = secrets.token_urlsafe(16)
        return _TEMPLATES.TemplateResponse(
            request,
            "index.html",
            {
                "model": model,
                "corpus": corpus,
                "k": k,
                "max_chars": MAX_QUESTION_CHARS,
                "nonce": nonce,
            },
            headers={"Content-Security-Policy": _content_security_policy(nonce)},
        )

    @app.post("/ask")
    def ask(body: AskRequest) -> AskResponse:
        with lock:
            timed = _TimedRetriever(retriever)
            started = time.perf_counter()
            try:
                result = answer_question(body.question, timed, backend, k=k)
            except BackendError as e:
                _log.warning("ask failed in the model: %s", e)
                raise HTTPException(
                    status_code=503, detail=f"The model could not answer: {e}"
                ) from e
            total = time.perf_counter() - started
        response = build_response(result, model, timed.seconds, total)
        _log.info(
            "ask retrieved=%s abstained=%s citations=%d retrieval_s=%.2f generation_s=%.2f",
            [c.se_number for c in response.chunks],
            response.abstention.abstained,
            len(response.citations),
            response.retrieval_seconds,
            response.generation_seconds,
        )
        return response

    return app


def _listen(host: str, port: int) -> socket.socket:
    return socket.create_server((host, port))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--chunks", type=Path, default=Path("chunks.jsonl"))
    parser.add_argument("--vectors", type=Path, help="defaults to <chunks>.vectors.npz")
    parser.add_argument("--host", default="127.0.0.1", help="a name or an IPv4 address")
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="NAME",
        help="another name the app may be reached by, e.g. this Mac's name on the network; "
        "repeatable",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--model", default=None, help="MLX model that answers")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    if ":" in args.host:
        parser.error("IPv6 addresses are not supported; use 127.0.0.1, localhost or 0.0.0.0")

    from retrieval.dense import embedding_text, load_chunk_records
    from retrieval.embeddings import FastEmbedEmbedder
    from retrieval.vectors import VectorFileError, check_against, default_path, load_vectors

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("serving").setLevel(logging.INFO)
    chunks_path: Path = args.chunks
    vectors_path: Path = args.vectors or default_path(chunks_path)
    if not chunks_path.exists():
        print(
            f"No chunk index at {chunks_path}. Build it with:\n"
            f"  python -m ingest.fetch proposals\n"
            f"  python -m ingest.build_index proposals {chunks_path}",
            file=sys.stderr,
        )
        return 2

    def refuse(error: VectorFileError) -> int:
        out = f" --out {vectors_path}" if args.vectors else ""
        print(
            f"{error}.\nCompute the vectors for {chunks_path} with:\n"
            f"  python -m ingest.embed {chunks_path}{out}",
            file=sys.stderr,
        )
        return 2

    started = time.monotonic()
    records = load_chunk_records(chunks_path)
    texts = [embedding_text(record) for record in records]
    try:
        vectors = load_vectors(
            vectors_path, texts, FastEmbedEmbedder.MODEL_NAME, FastEmbedEmbedder.DIMENSION
        )
    except VectorFileError as e:
        return refuse(e)

    try:
        listener = _listen(args.host, args.port)
    except OSError as e:
        print(f"Cannot listen on {args.host}:{args.port}: {e}", file=sys.stderr)
        return 2

    with listener:
        embedder = FastEmbedEmbedder()
        try:
            check_against(embedder, texts, vectors)
        except VectorFileError as e:
            return refuse(e)

        import uvicorn
        from qdrant_client import QdrantClient

        from agent.backends import MLXBackend
        from retrieval.bm25 import BM25Index
        from retrieval.dense import DenseRetriever
        from retrieval.hybrid import HybridRetriever
        from retrieval.rerank import CrossEncoderReranker

        retriever = HybridRetriever(
            DenseRetriever(embedder, QdrantClient(location=":memory:")),
            BM25Index(),
            CrossEncoderReranker(),
        )
        retriever.build(records, vectors)
        try:
            backend = MLXBackend(args.model)
        except BackendError as e:
            print(f"{e}", file=sys.stderr)
            return 1

        model_name = args.model or MLXBackend.MODEL_NAME
        proposals = len({record.filename for record in records})
        # Binding every interface does not widen who may ask: a wildcard is not a
        # host name a request can carry, and other names are allowed only when
        # given with --allow-host, so rebinding a domain to 127.0.0.1 still fails.
        names = {*LOCAL_HOSTS, *args.allow_host}
        if args.host not in ("0.0.0.0", ""):
            names.add(args.host)
        app = create_app(
            retriever,
            backend,
            model=f"{model_name.rsplit('/', 1)[-1]} via MLX, on this Mac",
            corpus=f"{len(records)} chunks from {proposals} proposals",
            k=args.k,
            allowed_hosts=sorted(names),
        )
        port = listener.getsockname()[1]
        shown = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
        print(
            f"Ready in {time.monotonic() - started:.1f}s at http://{shown}:{port}",
            file=sys.stderr,
        )
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        try:
            server.run(sockets=[listener])
        except KeyboardInterrupt:
            # Ctrl-C is how the app is stopped. uvicorn shuts down gracefully
            # and then re-raises it, which uvicorn.run() would have swallowed.
            pass
    return 0 if server.started else 1


if __name__ == "__main__":
    raise SystemExit(main())
