"""Parse the metadata header block of a Swift Evolution proposal.

Real headers are inconsistent: bold markers around Status vary in spacing
and sometimes close mid-sentence, field names pluralize differently
(Author/Authors), and author lists wrap onto indented continuation lines
with no bullet. Parsing is best-effort per field: anything this cannot make
sense of is left as None rather than raising, so one malformed proposal
never blocks ingesting the rest of the corpus.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SE_NUMBER_RE = re.compile(r"^(\d{4})-")
_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")
_FIELD_RE = re.compile(r"^\*\s+([A-Za-z ]+?):\s*(.*)$")
_HEADING2_RE = re.compile(r"^## ", re.MULTILINE)
_AUTHOR_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_SWIFT_VERSION_RE = re.compile(r"Swift\s+([\d.]+|Next)", re.IGNORECASE)

_FIELD_ALIASES = {
    "author": "authors",
    "authors": "authors",
    "review manager": "review_manager",
    "status": "status",
}

# Longest/most specific prefix first: "implemented with modifications" must
# win over the bare "implemented" prefix it also starts with.
_KNOWN_STATUS_PREFIXES = (
    "implemented with modifications",
    "partially implemented",
    "implemented",
    "accepted with modifications",
    "accepted",
    "active review",
    "returned for revision",
    "rejected",
    "withdrawn",
    "expired",
    "previewing",
)


@dataclass(frozen=True)
class Author:
    name: str
    url: str | None


@dataclass(frozen=True)
class ProposalHeader:
    title: str | None
    status_raw: str | None
    status: str | None
    swift_version: str | None
    authors: list[Author] = field(default_factory=list)
    review_manager: Author | None = None


def se_number_from_filename(filename: str) -> int | None:
    match = _SE_NUMBER_RE.match(filename)
    return int(match.group(1)) if match else None


def extract_body(text: str) -> str:
    """Everything from the first '## ' section heading onward; '' if there is none."""
    match = _HEADING2_RE.search(text)
    return text[match.start() :] if match else ""


def _parse_authors(raw: str) -> list[Author]:
    """Split on commas; a segment with a markdown link is a linked author, else a bare name."""
    authors: list[Author] = []
    for segment in raw.split(","):
        segment = segment.strip()
        if not segment:
            continue
        link_match = _AUTHOR_LINK_RE.search(segment)
        if link_match:
            authors.append(Author(name=link_match.group(1), url=link_match.group(2)))
        else:
            authors.append(Author(name=segment, url=None))
    return authors


def _parse_single_author(raw: str) -> Author | None:
    authors = _parse_authors(raw)
    if authors:
        return authors[0]
    stripped = raw.strip()
    return Author(name=stripped, url=None) if stripped else None


def _normalize_status(raw: str) -> str | None:
    lowered = raw.strip().lower()
    for prefix in _KNOWN_STATUS_PREFIXES:
        if lowered.startswith(prefix):
            return prefix
    return None


def _extract_swift_version(raw: str) -> str | None:
    match = _SWIFT_VERSION_RE.search(raw)
    return match.group(1) if match else None


def _collect_raw_fields(text: str) -> dict[str, str]:
    raw_fields: dict[str, str] = {}
    current: str | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            break
        field_match = _FIELD_RE.match(line)
        if field_match:
            current = _FIELD_ALIASES.get(field_match.group(1).strip().lower())
            if current:
                raw_fields[current] = field_match.group(2).strip()
        elif current and line.strip():
            raw_fields[current] = raw_fields[current] + " " + line.strip()
        else:
            current = None
    return raw_fields


def parse_header(text: str) -> ProposalHeader:
    title = None
    for line in text.splitlines():
        title_match = _TITLE_RE.match(line)
        if title_match:
            title = title_match.group(1)
            break

    raw_fields = _collect_raw_fields(text)

    status_raw = None
    status = None
    swift_version = None
    if "status" in raw_fields:
        status_raw = raw_fields["status"].replace("**", "").strip() or None
        if status_raw:
            status = _normalize_status(status_raw)
            swift_version = _extract_swift_version(status_raw)

    authors = _parse_authors(raw_fields["authors"]) if "authors" in raw_fields else []
    review_manager = (
        _parse_single_author(raw_fields["review_manager"])
        if "review_manager" in raw_fields
        else None
    )

    return ProposalHeader(
        title=title,
        status_raw=status_raw,
        status=status,
        swift_version=swift_version,
        authors=authors,
        review_manager=review_manager,
    )
