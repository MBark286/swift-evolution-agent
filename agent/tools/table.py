"""The per-proposal table, loaded for the lookup tools.

ProposalTable.load(path, chunk_records) reads the rows ingest.build_index
wrote next to the chunks (ingest.table) and checks them against the chunk
records the retriever was built from. A table from another build still loads
and answers every lookup, only with facts about other text: a status that
changed, a proposal whose chunks moved, a count of sections that are not
there. So loading refuses it, and every refusal names the command that
rebuilds both files.

Raises TableFileError when the file is missing, is not UTF-8 JSON lines, or
has a row without a field it needs, or with a field of the wrong type, or
two rows for one number or one file. Raises TableMismatch when any of these
hold:
- a row's chunk_count differs from the number of chunk records with its
  filename;
- a numbered file with chunk records has no row, which covers a file listed
  only in another row's other_files;
- a chunk record's number, title, status or Swift version differs from its
  row's.
Chunk records whose file name carries no number are not checked: no lookup
can reach them.

People are derived at load time, keyed by the `person` ingest wrote (a GitHub
handle, or "name:" and a folded name). A person's forms are every name
written for them, folded, with each nickname as a form of its own
(ingest.names), and their handle.

`digest` is the sha256 of the file's bytes, so a trace can record which
table answered: the corpus is fetched from an unpinned branch.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ingest.names import name_forms
from retrieval.dense import ChunkRecord

REBUILD_COMMAND = "python -m ingest.build_index proposals chunks.jsonl"

# A relation is stated by the proposal that names the other. The table also
# derives the reverse of two kinds, so that a proposal's card can say what
# came after it: SE-0484 states "previous: SE-0195", and SE-0195 gets
# "later: SE-0484".
_REVERSE_KINDS = {"previous": "later", "superseded_by": "supersedes"}
# A stated relation that already says what a derived one would.
_SAME_AS_DERIVED = {"later": ("next", "later"), "supersedes": ("supersedes",)}


class TableFileError(Exception):
    """The table file is missing or is not a table."""


class TableMismatch(Exception):
    """The table describes other chunks than the ones it is loaded with."""


@dataclass(frozen=True)
class PersonName:
    """One author or review manager as a proposal writes them."""

    name: str
    url: str | None
    person: str


@dataclass(frozen=True)
class Relation:
    kind: str
    se_number: int


@dataclass(frozen=True)
class ProposalRow:
    se_number: int
    filename: str
    other_files: tuple[str, ...]
    title: str | None
    status: str | None
    status_raw: str | None
    swift_version: str | None
    authors: tuple[PersonName, ...]
    author_notes: tuple[str, ...]
    review_managers: tuple[PersonName, ...]
    review_manager_raw: str | None
    relations: tuple[Relation, ...]
    revision_links: tuple[str, ...]
    sections: tuple[str, ...]
    chunk_count: int


@dataclass(frozen=True)
class Person:
    key: str
    handle: str | None
    names: tuple[str, ...]
    """Every name written for them, most written first."""
    forms: frozenset[str]
    authored: tuple[int, ...]
    managed: tuple[int, ...]


class _Fields:
    """Typed reads from one decoded row, raising TableFileError that names
    the file, the line and the field."""

    def __init__(self, data: object, where: str) -> None:
        if not isinstance(data, dict):
            raise TableFileError(f"{where} is not a JSON object")
        self._data: dict[str, object] = data
        self._where = where

    def _get(self, name: str) -> object:
        if name not in self._data:
            raise TableFileError(f"{self._where} has no {name}")
        return self._data[name]

    def _wrong(self, name: str, expected: str) -> TableFileError:
        return TableFileError(f"{self._where}: {name} is not {expected}")

    def integer(self, name: str) -> int:
        value = self._get(name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._wrong(name, "an integer")
        return value

    def text(self, name: str) -> str:
        value = self._get(name)
        if not isinstance(value, str):
            raise self._wrong(name, "a string")
        return value

    def optional_text(self, name: str) -> str | None:
        value = self._get(name)
        if value is not None and not isinstance(value, str):
            raise self._wrong(name, "a string or null")
        return value

    def array(self, name: str) -> list[object]:
        value = self._get(name)
        if not isinstance(value, list):
            raise self._wrong(name, "a list")
        return value

    def texts(self, name: str) -> tuple[str, ...]:
        values = self.array(name)
        if not all(isinstance(v, str) for v in values):
            raise self._wrong(name, "a list of strings")
        return tuple(str(v) for v in values)

    def nested(self, name: str) -> list[_Fields]:
        return [
            _Fields(item, f"{self._where}, {name}[{i}]") for i, item in enumerate(self.array(name))
        ]


def _person_name(fields: _Fields) -> PersonName:
    return PersonName(
        name=fields.text("name"), url=fields.optional_text("url"), person=fields.text("person")
    )


def _row(data: object, where: str) -> ProposalRow:
    fields = _Fields(data, where)
    return ProposalRow(
        se_number=fields.integer("se_number"),
        filename=fields.text("filename"),
        other_files=fields.texts("other_files"),
        title=fields.optional_text("title"),
        status=fields.optional_text("status"),
        status_raw=fields.optional_text("status_raw"),
        swift_version=fields.optional_text("swift_version"),
        authors=tuple(_person_name(f) for f in fields.nested("authors")),
        author_notes=fields.texts("author_notes"),
        review_managers=tuple(_person_name(f) for f in fields.nested("review_managers")),
        review_manager_raw=fields.optional_text("review_manager_raw"),
        relations=tuple(
            Relation(kind=f.text("kind"), se_number=f.integer("se_number"))
            for f in fields.nested("relations")
        ),
        revision_links=fields.texts("revision_links"),
        sections=fields.texts("sections"),
        chunk_count=fields.integer("chunk_count"),
    )


def _read_rows(path: Path) -> tuple[list[ProposalRow], str]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise TableFileError(f"{path} does not exist. Build it with: {REBUILD_COMMAND}") from None
    except OSError as e:
        raise TableFileError(f"{path} cannot be read: {e}") from e
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise TableFileError(f"{path} is not UTF-8: {e}") from e
    rows: list[ProposalRow] = []
    # Only "\n" ends a line, as in the chunk file: str.splitlines() also
    # breaks at U+2028, U+2029 and U+0085, which json.dumps(ensure_ascii=False)
    # writes raw inside a string, and would cut such a row in two.
    for number, line in enumerate(text.split("\n"), start=1):
        line = line.removesuffix("\r")
        if not line.strip():
            continue
        where = f"{path} line {number}"
        try:
            data = json.loads(line)
        except (ValueError, RecursionError) as e:
            raise TableFileError(f"{where} is not JSON: {e}") from e
        rows.append(_row(data, where))
    return rows, hashlib.sha256(raw).hexdigest()


def _differences(rows: Sequence[ProposalRow], chunk_records: Iterable[ChunkRecord]) -> list[str]:
    by_file: dict[str, list[ChunkRecord]] = defaultdict(list)
    for record in chunk_records:
        by_file[record.filename].append(record)
    row_by_file = {row.filename: row for row in rows}

    found: list[str] = []
    for filename, records in by_file.items():
        if filename not in row_by_file and records[0].se_number is not None:
            found.append(f"{filename} has {len(records)} chunks and no row")
    for row in rows:
        records = by_file.get(row.filename, [])
        if len(records) != row.chunk_count:
            found.append(
                f"SE-{row.se_number:04d}'s row counts {row.chunk_count} chunks of "
                f"{row.filename}, the chunk file has {len(records)}"
            )
        differing = next(
            (
                (name, in_row, in_chunk)
                for record in records
                for name, in_row, in_chunk in (
                    ("number", row.se_number, record.se_number),
                    ("title", row.title, record.title),
                    ("status", row.status, record.status),
                    ("swift_version", row.swift_version, record.swift_version),
                )
                if in_row != in_chunk
            ),
            None,
        )
        if differing:
            name, in_row, in_chunk = differing
            found.append(
                f"{row.filename}: the row's {name} is {in_row!r}, its chunks' {in_chunk!r}"
            )
    return found


def _people(rows: Sequence[ProposalRow]) -> dict[str, Person]:
    spellings: dict[str, Counter[str]] = defaultdict(Counter)
    authored: dict[str, list[int]] = defaultdict(list)
    managed: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        for role, by_person in ((row.authors, authored), (row.review_managers, managed)):
            for written in role:
                spellings[written.person][written.name] += 1
                if row.se_number not in by_person[written.person]:
                    by_person[written.person].append(row.se_number)

    people: dict[str, Person] = {}
    for key, counts in spellings.items():
        handle = None if key.startswith("name:") else key
        names = tuple(name for name, _ in counts.most_common())
        forms = {form for name in names for form in name_forms(name)}
        if handle:
            forms.add(handle)
        people[key] = Person(
            key=key,
            handle=handle,
            names=names,
            forms=frozenset(forms),
            authored=tuple(authored.get(key, [])),
            managed=tuple(managed.get(key, [])),
        )
    return people


class ProposalTable:
    def __init__(self, rows: Sequence[ProposalRow], digest: str) -> None:
        """Rows as written, checked for nothing but duplicates: load() is the
        way in for a table that answers questions."""
        self.rows: dict[int, ProposalRow] = {}
        files: set[str] = set()
        for row in sorted(rows, key=lambda r: r.se_number):
            if row.se_number in self.rows:
                raise TableFileError(f"two rows for SE-{row.se_number:04d}")
            if row.filename in files:
                raise TableFileError(f"two rows for {row.filename}")
            self.rows[row.se_number] = row
            files.add(row.filename)
        self.digest = digest
        self.people = _people(list(self.rows.values()))
        self._derived: dict[int, list[Relation]] = defaultdict(list)
        for row in self.rows.values():
            for relation in row.relations:
                kind = _REVERSE_KINDS.get(relation.kind)
                if kind and relation.se_number in self.rows:
                    self._derived[relation.se_number].append(Relation(kind, row.se_number))

    @classmethod
    def load(cls, path: Path, chunk_records: Sequence[ChunkRecord]) -> ProposalTable:
        rows, digest = _read_rows(path)
        try:
            table = cls(rows, digest)
        except TableFileError as e:
            raise TableFileError(f"{path} has {e}") from None
        differences = _differences(list(table.rows.values()), chunk_records)
        if differences:
            shown = "; ".join(differences[:3])
            more = f" and {len(differences) - 3} more" if len(differences) > 3 else ""
            raise TableMismatch(
                f"{path} does not describe the chunks it is loaded with: {shown}{more}. "
                f"Rebuild both with: {REBUILD_COMMAND}"
            )
        return table

    def get(self, se_number: int) -> ProposalRow | None:
        return self.rows.get(se_number)

    @property
    def number_range(self) -> tuple[int, int] | None:
        """The lowest and highest SE numbers in the table, or None if empty."""
        if not self.rows:
            return None
        return min(self.rows), max(self.rows)

    def relations_of(self, se_number: int) -> list[Relation]:
        """The relations the proposal states, then the ones derived from
        proposals that name it, leaving out a derived one it already states."""
        row = self.rows.get(se_number)
        stated = list(row.relations) if row else []
        derived: list[Relation] = []
        for relation in sorted(self._derived.get(se_number, []), key=lambda r: r.se_number):
            same = _SAME_AS_DERIVED[relation.kind]
            if any(s.kind in same and s.se_number == relation.se_number for s in stated):
                continue
            if relation not in derived:
                derived.append(relation)
        return stated + derived
