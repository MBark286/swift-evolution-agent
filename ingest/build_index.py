"""Build the chunk index artifact, and the per-proposal table next to it,
from a directory of proposal markdown files.

Run as: python -m ingest.build_index <source-dir> <output.jsonl> [--proposals PATH]
        [--max-chars N] [--overlap N]

Every file is parsed and the table built before anything is written, and
both files are written under temporary names and renamed into place only
once both are complete. A corpus the table refuses (ingest.table), or an
output path that cannot be written, leaves the previous chunk file and
table as they were, never one without the other.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

from .proposal import Proposal, parse_proposal
from .source import LocalProposalSource, ProposalSource
from .table import Row, default_path, proposal_rows, table_report


def _chunk_records(proposals: list[Proposal]) -> list[dict[str, object]]:
    return [
        {
            "se_number": proposal.se_number,
            "filename": proposal.filename,
            "title": proposal.header.title,
            "status": proposal.header.status,
            "swift_version": proposal.header.swift_version,
            "section": chunk.heading,
            "chunk_index": chunk.index,
            "text": chunk.text,
        }
        for proposal in proposals
        for chunk in proposal.chunks
    ]


def _write_all(files: Iterable[tuple[Path, Iterable[object]]]) -> None:
    """Write each object as one JSON line to a temporary file next to its
    path, then rename every one into place; on any failure, remove them."""
    written: list[tuple[Path, Path]] = []
    try:
        for path, objects in files:
            temporary = path.with_name(path.name + ".tmp")
            written.append((temporary, path))
            with temporary.open("w", encoding="utf-8") as out:
                for obj in objects:
                    out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        for temporary, path in written:
            temporary.replace(path)
    finally:
        for temporary, _ in written:
            temporary.unlink(missing_ok=True)


def build_index(
    source: ProposalSource,
    output_path: Path,
    max_chars: int = 1500,
    overlap: int = 200,
    proposals_path: Path | None = None,
) -> tuple[int, list[Row]]:
    """(chunks written, table rows written). The rows go to `proposals_path`,
    by default ingest.table.default_path(output_path)."""
    proposals = [
        parse_proposal(name, source.read(name), max_chars=max_chars, overlap=overlap)
        for name in source.list_names()
    ]
    rows = proposal_rows(proposals)
    records = _chunk_records(proposals)
    _write_all([(output_path, records), (proposals_path or default_path(output_path), rows)])
    return len(records), rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--proposals", type=Path, default=None)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    source = LocalProposalSource(args.source_dir)
    proposals_path = args.proposals or default_path(args.output)
    written, rows = build_index(
        source,
        args.output,
        max_chars=args.max_chars,
        overlap=args.overlap,
        proposals_path=proposals_path,
    )
    print(f"wrote {written} chunks from {len(source.list_names())} proposals to {args.output}")
    print(f"wrote {len(rows)} proposal rows to {proposals_path}")
    for line in table_report(rows):
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
