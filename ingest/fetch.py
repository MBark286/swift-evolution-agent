"""Download proposals/*.md from swiftlang/swift-evolution into a local directory.

Run as: python -m ingest.fetch <dest-dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

from .source import GitHubProposalSource, download_to


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("usage: python -m ingest.fetch <dest-dir>", file=sys.stderr)
        return 2
    dest = Path(args[0])
    count = download_to(GitHubProposalSource(), dest)
    print(f"downloaded {count} proposals to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
