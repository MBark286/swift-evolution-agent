"""One row per proposal: the header facts the lookup tools read.

proposal_rows(proposals) takes every Proposal parsed in one ingest run and
returns one JSON-ready dict per SE number, sorted by number. It is written in
the same run as the chunks, from the same parsed files, so the two can be
checked against each other when they are loaded (agent.tools.table).

- A number published under several files gets one row. The file that is the
  proposal, the one with a status or with chunks, owns it; the others are
  listed in `other_files`. SE-0519 is published under a redirect stub's name
  as well as its own. Two files that are both the proposal raise ValueError
  naming both, since either row would hide the other.
- A file whose name carries no number has no row: nothing looks it up.
- Every author and review manager carries `person`, the key of the person
  behind the name: the GitHub handle from the link, else the handle of the
  one person already written under that folded name, else "name:" and the
  folded name. So "Doug Gregor" and "Douglas Gregor" are one person, and so
  is a name written once without its link. A link that is not to a GitHub
  profile counts as no link, so a person linked once to a web page is not
  split from their handle.
- `sections` are the top-level section names of the proposal's chunks, in
  order and without repeats, as a citation must write them.

table_report(rows) returns the summary lines ingest.build_index prints.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypedDict

from .headers import Author
from .names import fold_name, handle_from_url, name_forms
from .proposal import Proposal

# retrieval.dense.section_label gives a chunk with no heading, the text
# before a proposal's first section, this label.
_PREAMBLE_SECTION = "Introduction"
_SECTION_SEPARATOR = " > "
_SHIPPED = ("implemented", "implemented with modifications", "partially implemented", "previewing")


class PersonEntry(TypedDict):
    name: str
    url: str | None
    person: str


class RelationEntry(TypedDict):
    kind: str
    se_number: int


class Row(TypedDict):
    se_number: int
    filename: str
    other_files: list[str]
    title: str | None
    status: str | None
    status_raw: str | None
    swift_version: str | None
    authors: list[PersonEntry]
    author_notes: list[str]
    review_managers: list[PersonEntry]
    review_manager_raw: str | None
    relations: list[RelationEntry]
    revision_links: list[str]
    sections: list[str]
    chunk_count: int


def default_path(chunks_path: Path) -> Path:
    """Where the table for a chunk file lives unless told otherwise:
    chunks.jsonl -> chunks.proposals.jsonl, next to it."""
    return chunks_path.with_suffix(".proposals.jsonl")


def _is_the_proposal(proposal: Proposal) -> bool:
    return proposal.header.status is not None or bool(proposal.chunks)


def _owner(se_number: int, files: list[Proposal]) -> tuple[Proposal, list[str]]:
    files = sorted(files, key=lambda p: p.filename)
    proposals = [p for p in files if _is_the_proposal(p)]
    if len(proposals) > 1:
        names = ", ".join(p.filename for p in proposals)
        raise ValueError(
            f"SE-{se_number:04d} is published as more than one proposal ({names}); "
            "each has a status or text of its own, so neither can own the row"
        )
    owner = proposals[0] if proposals else files[0]
    return owner, [p.filename for p in files if p is not owner]


def _primary_form(name: str) -> str:
    forms = name_forms(name)
    return forms[0] if forms else fold_name(name)


def _person_keys(proposals: Sequence[Proposal]) -> Callable[[Author], str]:
    """The key function for every author and review manager in `proposals`."""
    handles_by_form: dict[str, set[str]] = defaultdict(set)
    for proposal in proposals:
        for person in (*proposal.header.authors, *proposal.header.review_managers):
            handle = handle_from_url(person.url)
            if handle:
                for form in (*name_forms(person.name), handle):
                    handles_by_form[form].add(handle)

    def key(person: Author) -> str:
        handle = handle_from_url(person.url)
        if handle:
            return handle
        form = _primary_form(person.name)
        handles = handles_by_form.get(form, set())
        if len(handles) == 1:
            return next(iter(handles))
        return f"name:{form}"

    return key


def _people(people: Sequence[Author], key: Callable[[Author], str]) -> list[PersonEntry]:
    return [{"name": p.name, "url": p.url, "person": key(p)} for p in people]


def _sections(proposal: Proposal) -> list[str]:
    sections: list[str] = []
    for chunk in proposal.chunks:
        label = chunk.heading or _PREAMBLE_SECTION
        top = label.split(_SECTION_SEPARATOR, 1)[0]
        if top not in sections:
            sections.append(top)
    return sections


def proposal_rows(proposals: Sequence[Proposal]) -> list[Row]:
    by_number: dict[int, list[Proposal]] = defaultdict(list)
    for proposal in proposals:
        if proposal.se_number is not None:
            by_number[proposal.se_number].append(proposal)
    owners = {n: _owner(n, files) for n, files in by_number.items()}
    key = _person_keys([owner for owner, _ in owners.values()])

    rows: list[Row] = []
    for number in sorted(owners):
        owner, other_files = owners[number]
        header = owner.header
        rows.append(
            {
                "se_number": number,
                "filename": owner.filename,
                "other_files": other_files,
                "title": header.title,
                "status": header.status,
                "status_raw": header.status_raw,
                "swift_version": header.swift_version,
                "authors": _people(header.authors, key),
                "author_notes": list(header.author_notes),
                "review_managers": _people(header.review_managers, key),
                "review_manager_raw": header.review_manager_raw,
                "relations": [{"kind": r.kind, "se_number": r.se_number} for r in header.relations],
                "revision_links": list(header.revision_links),
                "sections": _sections(owner),
                "chunk_count": len(owner.chunks),
            }
        )
    return rows


def table_report(rows: Sequence[Row]) -> list[str]:
    """What the table holds, in the terms the lookup tools filter by."""
    lines: list[str] = []
    for row in rows:
        if row["other_files"]:
            others = ", ".join(row["other_files"])
            lines.append(
                f"SE-{row['se_number']:04d} is {row['filename']}, also published as {others}"
            )

    statuses = {row["status"] for row in rows if row["status"] is not None}
    no_status = sum(1 for row in rows if row["status"] is None)
    lines.append(f"status: {len(statuses)} values, missing for {no_status}")

    versions = {row["swift_version"] for row in rows if row["swift_version"] is not None}
    unversioned = [row for row in rows if row["swift_version"] is None]
    shipped = [f"SE-{row['se_number']:04d}" for row in unversioned if row["status"] in _SHIPPED]
    lines.append(
        f"swift_version: {len(versions)} values, missing for {len(unversioned)}: "
        f"{len(unversioned) - len(shipped)} never shipped, "
        f"{len(shipped)} implemented or previewing ({', '.join(shipped) or 'none'})"
    )

    spellings: dict[str, Counter[str]] = defaultdict(Counter)
    authored: Counter[str] = Counter()
    managed: Counter[str] = Counter()
    for row in rows:
        for people, counts in ((row["authors"], authored), (row["review_managers"], managed)):
            for person in people:
                spellings[person["person"]][person["name"]] += 1
            counts.update({person["person"] for person in people})
    lines.append(
        f"people: {len(spellings)} ({len(authored)} authors, {len(managed)} review managers)"
    )
    several = sorted(k for k, names in spellings.items() if len(names) > 1)
    lines.append(f"people written more than one way: {len(several)}")
    for k in several:
        written = ", ".join(f"{name} ({n})" for name, n in spellings[k].most_common())
        lines.append(f"  {k}: {written}; authored {authored[k]}, managed {managed[k]}")

    per_proposal = [len(row["sections"]) for row in rows if row["chunk_count"]]
    if per_proposal:
        median = statistics.median(per_proposal)
        lines.append(f"sections per proposal: median {median:g}, most {max(per_proposal)}")
    return lines
