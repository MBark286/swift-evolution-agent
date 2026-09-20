"""BM25 lexical search over the chunk corpus.

Complements dense retrieval: BM25 matches on exact terms (an SE number, an
API name) that a dense embedding can blur into "generically similar" text -
a known weakness of embedding similarity called "hubness". No model, no
network - rank_bm25 is pure Python term statistics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .dense import ChunkRecord, context_header

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class BM25Result:
    chunk: ChunkRecord
    score: float


class BM25Index:
    """search() raises RuntimeError if called before build(), matching DenseRetriever.
    build() computes the new index into locals first and only swaps it in on
    success, so a failed (re)build leaves the previous good index in place."""

    def __init__(self) -> None:
        self._records: list[ChunkRecord] = []
        self._token_sets: list[frozenset[str]] = []
        self._bm25: BM25Okapi | None = None
        self._built = False

    def build(self, records: list[ChunkRecord]) -> None:
        # Indexed on context_header + text, not text alone: a proposal's own
        # body almost never mentions its own number or title (see
        # context_header's docstring), so without the header baked into what
        # gets tokenized, BM25 can never match a query naming a proposal
        # directly against that proposal's own chunks - only against other
        # proposals that happen to cite it in passing.
        tokenized = [_tokenize(f"{context_header(record)}\n{record.text}") for record in records]
        # BM25Okapi divides by the number of terms with a computed idf; a corpus
        # where every document tokenizes to nothing (e.g. punctuation-only text)
        # would make that count zero and raise ZeroDivisionError inside it.
        bm25 = BM25Okapi(tokenized) if any(tokenized) else None

        self._records = records
        self._token_sets = [frozenset(tokens) for tokens in tokenized]
        self._bm25 = bm25
        self._built = True

    def search(self, query: str, k: int = 5) -> list[BM25Result]:
        if not self._built:
            raise RuntimeError("BM25Index.search() called before build()")
        if self._bm25 is None:
            return []

        query_tokens = _tokenize(query)
        query_token_set = set(query_tokens)
        if not query_token_set:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        # A real match can legitimately score 0 (a query term's idf is exactly 0
        # when it appears in precisely half the corpus) - exclude by genuine term
        # overlap instead of by score sign, so that case isn't dropped.
        return [
            BM25Result(chunk=self._records[i], score=float(scores[i]))
            for i in ranked
            if query_token_set & self._token_sets[i]
        ]
