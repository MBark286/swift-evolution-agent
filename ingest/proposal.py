"""Combine header parsing and chunking into one parsed proposal.

parse_proposal(filename, text) never raises on malformed input: a proposal
with no title, no metadata bullets, or no body sections at all (e.g. a
"this proposal was renamed" redirect stub) comes back with None/empty
header fields and an empty chunk list, rather than an exception, so one bad
file never blocks ingesting the rest of the corpus.
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunk import Chunk, chunk_body
from .headers import ProposalHeader, extract_body, parse_header, se_number_from_filename


@dataclass(frozen=True)
class Proposal:
    se_number: int | None
    filename: str
    header: ProposalHeader
    chunks: list[Chunk]


def parse_proposal(filename: str, text: str, max_chars: int = 1500, overlap: int = 200) -> Proposal:
    """Parse filename + raw markdown text into a Proposal; never raises (see module docstring)."""
    se_number = se_number_from_filename(filename)
    header = parse_header(text, se_number)
    body = extract_body(text)
    chunks = chunk_body(body, max_chars=max_chars, overlap=overlap)
    return Proposal(
        se_number=se_number,
        filename=filename,
        header=header,
        chunks=chunks,
    )
