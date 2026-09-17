"""Build the chunk index artifact from a directory of proposal markdown files.

Run as: python -m ingest.build_index <source-dir> <output.jsonl> [--max-chars N] [--overlap N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .headers import Author
from .proposal import parse_proposal
from .source import LocalProposalSource, ProposalSource


def _author_dict(author: Author) -> dict[str, str | None]:
    return {"name": author.name, "url": author.url}


def build_index(
    source: ProposalSource, output_path: Path, max_chars: int = 1500, overlap: int = 200
) -> int:
    count = 0
    with output_path.open("w", encoding="utf-8") as out:
        for name in source.list_names():
            proposal = parse_proposal(name, source.read(name), max_chars=max_chars, overlap=overlap)
            review_manager = proposal.header.review_manager
            for chunk in proposal.chunks:
                record = {
                    "se_number": proposal.se_number,
                    "filename": proposal.filename,
                    "title": proposal.header.title,
                    "status": proposal.header.status,
                    "swift_version": proposal.header.swift_version,
                    "authors": [_author_dict(a) for a in proposal.header.authors],
                    "review_manager": _author_dict(review_manager) if review_manager else None,
                    "section": chunk.heading,
                    "chunk_index": chunk.index,
                    "text": chunk.text,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    source = LocalProposalSource(args.source_dir)
    written = build_index(source, args.output, max_chars=args.max_chars, overlap=args.overlap)
    print(f"wrote {written} chunks from {len(source.list_names())} proposals to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
