"""Where proposal markdown text comes from.

Production reads a fresh download from swiftlang/swift-evolution
(GitHubProposalSource); tests read a fixture directory through the same
LocalProposalSource used to serve an already-downloaded checkout, so ingest
logic is exercised without ever touching the network.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Protocol


class ProposalSource(Protocol):
    def list_names(self) -> list[str]:
        """Names of every proposal markdown file this source can serve."""
        ...

    def read(self, name: str) -> str:
        """Return the raw markdown text of one proposal."""
        ...


class LocalProposalSource:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def list_names(self) -> list[str]:
        return sorted(p.name for p in self._directory.glob("*.md"))

    def read(self, name: str) -> str:
        return (self._directory / name).read_text(encoding="utf-8")


class GitHubProposalSource:
    """Lists via the GitHub contents API; reads files from raw.githubusercontent.com."""

    def __init__(self, repo: str = "swiftlang/swift-evolution", ref: str = "main") -> None:
        self._repo = repo
        self._ref = ref

    def list_names(self) -> list[str]:
        url = f"https://api.github.com/repos/{self._repo}/contents/proposals?ref={self._ref}"
        with urllib.request.urlopen(url, timeout=30) as response:
            entries = json.load(response)
        return sorted(entry["name"] for entry in entries if entry["name"].endswith(".md"))

    def read(self, name: str) -> str:
        url = f"https://raw.githubusercontent.com/{self._repo}/{self._ref}/proposals/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read().decode("utf-8")


def download_to(source: ProposalSource, dest_dir: Path) -> int:
    """Write every file the source serves into dest_dir. Returns the count written."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    names = source.list_names()
    for name in names:
        (dest_dir / name).write_text(source.read(name), encoding="utf-8")
    return len(names)
