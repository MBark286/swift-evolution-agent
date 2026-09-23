"""Parse the metadata header block of a Swift Evolution proposal.

Real headers are inconsistent: bold markers around Status vary in spacing
and sometimes close mid-sentence, field names pluralize differently
(Author/Authors, Previous Revision/Previous Revisions/Previous versions),
author lists wrap onto indented continuation lines with no bullet, links are
written inline, as references resolved at the bottom of the file, or with a
missing comma between two of them, and a few headers keep template fields
inside an HTML comment. Parsing is best-effort per field: anything this cannot
make sense of is left empty rather than raising, so one malformed proposal
never blocks ingesting the rest of the corpus.

The header block is everything before the first '## ' heading. HTML comments
are removed from it before any field is read, and a bullet at the start of a
line ends the field before it, so a stray bullet is never read as part of the
field above it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SE_NUMBER_RE = re.compile(r"^(\d{4})-")
_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")
_FIELD_RE = re.compile(r"^\*\s+([A-Za-z ]+?):\s*(.*)$")
_HEADING2_RE = re.compile(r"^## ", re.MULTILINE)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SWIFT_VERSION_RE = re.compile(r"Swift\s+([\d.]+|Next)", re.IGNORECASE)
# [text](url), [text][label], [text][] and, when a definition exists, [text].
# The text may hold one level of brackets itself: SE-0253 links "[[1]](...)".
_LINK_RE = re.compile(r"\[((?:[^\[\]]|\[[^\]]*\])+)\](?:\(([^)\s]+)[^)]*\)|\[([^\]]*)\])?")
_REFERENCE_RE = re.compile(r"^\s*\[([^\]]+)\]:\s*(\S+)", re.MULTILINE)
_SE_IN_TEXT_RE = re.compile(r"\bSE-?\s*(\d{1,4})\b", re.IGNORECASE)
_SE_IN_URL_RE = re.compile(r"(?:^|/)(\d{4})-[^/]*\.md")
_REVISION_URL_RE = re.compile(r"^https?://github\.com/[^/]+/swift-evolution/(?:blob|commit)/")
# SE-0226 writes "hhttps://": a typo in an otherwise good revision link.
_URL_SCHEME_TYPO_RE = re.compile(r"^h+ttps?://")
# A revision link that is still the proposal template's placeholder (SE-0519
# has one outside any comment), or one on a branch that moves, which cannot
# point at an earlier text (SE-0305 links to its own file on main).
_NOT_A_REVISION_RE = re.compile(r"\.\.\.|commit-ID|NNNN-filename|/blob/(?:main|master)/", re.I)
_BARE_REVISION_BULLET_RE = re.compile(r"^\*\s+\[(Previous Revision[^\]]*)\]\(([^)\s]+)\)", re.I)
_BULLET_RE = re.compile(r"^[*-] ")
_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
# A heading, a bold line, or a line ending in a colon, standing alone in the
# header block with its values on the bullets under it (SE-0437, SE-0086,
# SE-0395).
_LABEL_RE = re.compile(r"^(?:#{3,6}\s+(.+?)|\*\*(.+?)\*\*|([A-Za-z][A-Za-z ]+):)\s*$")
_PLACEHOLDER_PEOPLE = {"tbd", "n/a", "na", "none"}

_FIELD_ALIASES = {
    "author": "authors",
    "authors": "authors",
    "review manager": "review_manager",
    "review managers": "review_manager",
    "status": "status",
    "previous proposal": "previous",
    "previous proposals": "previous",
    "next proposal": "next",
    "superseded by": "superseded_by",
    "superseding proposal": "superseded_by",
    "related proposals": "related",
    "previous revision": "revision",
    "previous revisions": "revision",
    "previous versions": "revision",
    "prior revisions": "revision",
    "revision": "revision",
}
# Only these labels are read as fields, so that a table of contents or a
# review thread list under some other label is never taken for relations.
_LABEL_ALIASES = {
    "related proposals": "related",
    "related radars or swift bugs": "related",
    "suggested reading": "related",
    "revision history": "revision",
}
RELATION_KINDS = ("previous", "next", "superseded_by", "related")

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
class Relation:
    """A header link to another proposal: `kind` is one of RELATION_KINDS."""

    kind: str
    se_number: int


@dataclass(frozen=True)
class ProposalHeader:
    title: str | None
    status_raw: str | None
    status: str | None
    swift_version: str | None
    authors: list[Author] = field(default_factory=list)
    review_managers: list[Author] = field(default_factory=list)
    review_manager_raw: str | None = None
    author_notes: list[str] = field(default_factory=list)
    """Author-field text that names no one, such as "and several other folk"."""
    relations: list[Relation] = field(default_factory=list)
    revision_links: list[str] = field(default_factory=list)
    """Links to earlier revisions of this proposal's text on GitHub."""

    @property
    def review_manager(self) -> Author | None:
        return self.review_managers[0] if self.review_managers else None


def se_number_from_filename(filename: str) -> int | None:
    match = _SE_NUMBER_RE.match(filename)
    return int(match.group(1)) if match else None


def extract_body(text: str) -> str:
    """Everything from the first '## ' section heading onward; '' if there is none."""
    match = _HEADING2_RE.search(text)
    return text[match.start() :] if match else ""


def _header_block(text: str) -> str:
    match = _HEADING2_RE.search(text)
    block = text[: match.start()] if match else text
    return _COMMENT_RE.sub("", block)


def _references(text: str) -> dict[str, str]:
    """Reference-style link definitions, `[label]: url`, from the whole file."""
    return {m.group(1).strip().lower(): m.group(2) for m in _REFERENCE_RE.finditer(text)}


def _links(value: str, references: dict[str, str]) -> list[tuple[str, str | None]]:
    """(text, url) for every link in `value`, in order. A reference link whose
    label has no definition keeps its text with no url; a bracketed word with
    no definition and no link syntax is not a link at all."""
    found: list[tuple[str, str | None]] = []
    for match in _LINK_RE.finditer(value):
        text, inline, label = match.group(1), match.group(2), match.group(3)
        if inline is not None:
            found.append((text, inline))
        elif label is not None:
            found.append((text, references.get((label or text).strip().lower())))
        elif text.strip().lower() in references:
            found.append((text, references[text.strip().lower()]))
    return found


def _parse_people(raw: str, references: dict[str, str]) -> tuple[list[Author], list[str]]:
    """Every linked name becomes a person, even two with no comma between them;
    an unlinked segment is a person unless, once a leading "and" is dropped, it
    starts with a lowercase word, in which case it is kept as a note."""
    people: list[Author] = []
    notes: list[str] = []
    for segment in raw.split(","):
        segment = segment.strip()
        if not segment:
            continue
        links = _links(segment, references)
        if links:
            people.extend(Author(name=text.strip(), url=url) for text, url in links)
            continue
        name = re.sub(r"^and\s+", "", segment, flags=re.IGNORECASE).strip()
        if name and name[0].islower():
            notes.append(segment)
        elif name:
            people.append(Author(name=name, url=None))
    return people, notes


def _se_numbers(value: str, references: dict[str, str], own: int | None) -> list[int]:
    """The proposals a relation field links to, in order, from the link text
    ("SE-0195") or, failing that, from the target's file name."""
    numbers: list[int] = []
    for text, url in _links(value, references):
        match = _SE_IN_TEXT_RE.search(text)
        if not match and url:
            match = _SE_IN_URL_RE.search(url)
        if match:
            number = int(match.group(1))
            if number != own and number not in numbers:
                numbers.append(number)
    return numbers


def _normalize_status(raw: str) -> str | None:
    lowered = raw.strip().lower()
    for prefix in _KNOWN_STATUS_PREFIXES:
        if lowered.startswith(prefix):
            return prefix
    return None


def _extract_swift_version(raw: str) -> str | None:
    match = _SWIFT_VERSION_RE.search(raw)
    return match.group(1) if match else None


def _collect_raw_fields(block: str) -> tuple[list[tuple[str, str]], list[str]]:
    """(field key, value) pairs in header order, with continuation lines joined,
    and the urls of bare "Previous Revision" bullets that carry no field name.

    A field is either `* Name: value`, or a label line from _LABEL_ALIASES
    whose values are the bullets under it, blank lines allowed between them."""
    fields: list[tuple[str, str]] = []
    bare_revisions: list[str] = []
    current: int | None = None
    listed: str | None = None
    for line in block.splitlines():
        field_match = _FIELD_RE.match(line)
        if field_match:
            key = _FIELD_ALIASES.get(field_match.group(1).strip().lower())
            current, listed = None, None
            if key:
                fields.append((key, field_match.group(2).strip()))
                current = len(fields) - 1
            continue
        label = _LABEL_RE.match(_TAG_RE.sub("", line).strip())
        if label and not _BULLET_RE.match(line):
            text = next(group for group in label.groups() if group)
            current, listed = None, _LABEL_ALIASES.get(text.strip().rstrip(":").lower())
            continue
        if _BULLET_RE.match(line):
            current = None
            if listed:
                fields.append((listed, line[2:].strip()))
                continue
            revision = _BARE_REVISION_BULLET_RE.match(line)
            if revision:
                bare_revisions.append(revision.group(2))
            continue
        if not line.strip():
            current = None
            continue
        listed = None
        if current is not None:
            key, value = fields[current]
            fields[current] = (key, (value + " " + line.strip()).strip())
    return fields, bare_revisions


def parse_header(text: str, se_number: int | None = None) -> ProposalHeader:
    """`se_number` is the proposal's own number, left out of its relations."""
    title = None
    for line in text.splitlines():
        title_match = _TITLE_RE.match(line)
        if title_match:
            title = title_match.group(1)
            break

    references = _references(text)
    fields, bare_revisions = _collect_raw_fields(_header_block(text))
    last = {key: value for key, value in fields}

    status_raw = None
    status = None
    swift_version = None
    if "status" in last:
        status_raw = last["status"].replace("**", "").strip() or None
        if status_raw:
            status = _normalize_status(status_raw)
            swift_version = _extract_swift_version(status_raw)

    authors, notes = _parse_people(last.get("authors", ""), references)
    review_manager_raw = last.get("review_manager")
    review_managers: list[Author] = []
    if review_manager_raw is not None:
        people, _ = _parse_people(review_manager_raw, references)
        review_managers = [p for p in people if p.name.lower() not in _PLACEHOLDER_PEOPLE]

    relations: list[Relation] = []
    revision_links: list[str] = []
    for key, value in fields:
        if key in RELATION_KINDS:
            for number in _se_numbers(value, references, se_number):
                relation = Relation(kind=key, se_number=number)
                if relation not in relations:
                    relations.append(relation)
        elif key == "revision":
            revision_links.extend(url for _, url in _links(value, references) if url)
    revision_links.extend(bare_revisions)
    revision_links = [
        fixed
        for fixed in (_URL_SCHEME_TYPO_RE.sub("https://", url) for url in revision_links)
        if _REVISION_URL_RE.match(fixed) and not _NOT_A_REVISION_RE.search(fixed)
    ]

    return ProposalHeader(
        title=title,
        status_raw=status_raw,
        status=status,
        swift_version=swift_version,
        authors=authors,
        review_managers=review_managers,
        review_manager_raw=review_manager_raw,
        author_notes=notes,
        relations=relations,
        revision_links=list(dict.fromkeys(revision_links)),
    )
