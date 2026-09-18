"""Split a proposal body into citable chunks.

Chunking is by section heading ('## ...'), with a hard size cap and overlap
for sections that exceed it. A split point is never chosen inside a fenced
code block, and neither is a heading match inside one: every chunk has a
balanced number of ``` markers. Each fenced block is treated as a single
atomic range from its opening ``` through its closing ```; a split point
that would fall anywhere inside that range (including on the delimiter
markers themselves) is pushed to the range's end. When a fence by itself
is longer than the cap, the chunk grows past the cap rather than cutting
the fence in half.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SECTION_HEADING_RE = re.compile(r"^## +(\S.*?)\s*$", re.MULTILINE)
_FENCE = "```"


@dataclass(frozen=True)
class Chunk:
    heading: str
    text: str
    index: int


def _fence_ranges(text: str) -> list[tuple[int, int]]:
    """[(open_start, close_end), ...] for each fenced block; an unterminated trailing
    fence extends to len(text)."""
    starts = []
    search_from = 0
    while True:
        idx = text.find(_FENCE, search_from)
        if idx == -1:
            break
        starts.append(idx)
        search_from = idx + len(_FENCE)

    ranges: list[tuple[int, int]] = []
    i = 0
    while i < len(starts):
        open_start = starts[i]
        if i + 1 < len(starts):
            close_end = starts[i + 1] + len(_FENCE)
            i += 2
        else:
            close_end = len(text)
            i += 1
        ranges.append((open_start, close_end))
    return ranges


def _inside_any_fence(pos: int, fence_ranges: list[tuple[int, int]]) -> bool:
    return any(open_start < pos < close_end for open_start, close_end in fence_ranges)


def _snap_past_fences(pos: int, fence_ranges: list[tuple[int, int]]) -> int:
    """pos, or the end of whichever fenced range it falls strictly inside (delimiters included)."""
    for open_start, close_end in fence_ranges:
        if open_start < pos < close_end:
            return close_end
    return pos


def _safe_split_point(
    text: str, target: int, lower_bound: int, fence_ranges: list[tuple[int, int]]
) -> int | None:
    """The nearest newline at or before target, outside every fence, no earlier than lower_bound."""
    pos = target
    while pos > lower_bound:
        if text[pos] == "\n" and not _inside_any_fence(pos, fence_ranges):
            return pos
        pos -= 1
    return None


def _next_start(
    end: int, overlap: int, lower_bound: int, fence_ranges: list[tuple[int, int]]
) -> int:
    """end - overlap, or end itself if this chunk was too small for that overlap to
    still be ahead of lower_bound - otherwise a long fence pinning end at a fixed
    position while lower_bound creeps toward it would advance by only 1 char per
    call, emitting thousands of near-duplicate, shrinking chunks."""
    candidate = end - overlap
    if candidate <= lower_bound:
        candidate = end
    return max(_snap_past_fences(candidate, fence_ranges), lower_bound + 1)


def _split_section(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    fence_ranges = _fence_ranges(text)
    parts: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        target = start + max_chars
        if target >= n:
            parts.append(text[start:])
            break

        end = _safe_split_point(text, target, start, fence_ranges)
        if end is None:
            # No safe newline in range: an open fence outlasts the cap. Grow to include it whole.
            end = _snap_past_fences(target, fence_ranges)

        parts.append(text[start:end])
        if end >= n:
            break
        start = _next_start(end, overlap, start, fence_ranges)

    return parts


def _heading_matches(body: str) -> list[re.Match[str]]:
    fence_ranges = _fence_ranges(body)
    return [
        m
        for m in _SECTION_HEADING_RE.finditer(body)
        if not _inside_any_fence(m.start(), fence_ranges)
    ]


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split body into (heading, text) pairs on '## ' headings; '' heading for any preamble.

    A '## ' line inside a fenced code block is not a heading. A '## ' line
    with no non-space title text is not a heading either; its line stays
    part of whichever section (or preamble) it falls under.
    """
    matches = _heading_matches(body)
    if not matches:
        return [("", body)] if body.strip() else []

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0 and body[: matches[0].start()].strip():
        sections.append(("", body[: matches[0].start()]))

    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.append((match.group(1), body[start:end]))

    return sections


def chunk_body(body: str, max_chars: int = 1500, overlap: int = 200) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for heading, text in split_sections(body):
        for part in _split_section(text.strip(), max_chars, overlap):
            stripped = part.strip()
            if stripped:
                chunks.append(Chunk(heading=heading, text=stripped, index=index))
                index += 1
    return chunks
