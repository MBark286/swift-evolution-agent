"""Split a proposal body into citable chunks.

Chunking is by section heading ('##' through '######'), with a hard size
cap and overlap for sections that exceed it. A chunk never spans two
differently-titled subsections, however deeply nested - each chunk's
heading is the full ancestor path ("Detailed design > Atomic Types"), not
just the nearest '##'. A split point is never chosen inside a fenced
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

_SECTION_HEADING_RE = re.compile(r"^(#{2,6}) +(\S.*?)\s*$", re.MULTILINE)
_FENCE = "```"

_REFERENCE_ONLY_HEADINGS = {
    "table of contents",
    "contents",
    "mailing list",
    "swift-evolution thread",
    "swift-evolution threads",
}
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")


def _is_reference_only(heading: str, text: str) -> bool:
    """A chunk that is nothing but a list of links - retrieval or citation
    value near zero either way. Measured on the real corpus: "Table of
    Contents"/"Contents" sections average 11-12% surviving text after
    stripping markdown links (they're anchor lists duplicating headings
    that already exist as their own chunks), versus 80%+ survival for
    every other section type - the heading name alone is a reliable
    signal. The length check below catches one-off cases by the same
    logic regardless of heading (a lone forum-thread link, for example)."""
    if heading.strip().lower() in _REFERENCE_ONLY_HEADINGS:
        return True
    if not _MARKDOWN_LINK_RE.search(text):
        return False  # short-but-real content with no links is never reference-only
    return len(_MARKDOWN_LINK_RE.sub("", text).strip()) < 40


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


def _split_oversized_fence(part: str, max_chars: int) -> list[str]:
    """A lone fenced block longer than the cap, cut into cap-sized pieces that
    are each still a well-formed fence.

    _split_section grows a chunk past max_chars rather than cut a fence in
    half, which is right for a slightly oversized block but useless at the
    extreme: measured on the real corpus, all 150 chunks over 2048 chars are
    a single fence, the largest being SE-0166's "Unabridged API" section at
    42026 chars - 28x the cap, ~10k tokens, far past the 512-token window the
    cross-encoder scores within, so everything after its first fraction was
    invisible to ranking and unusable as an excerpt. Each piece re-opens the
    fence with the original info string, so the balanced-``` invariant holds.
    A single source line longer than the budget is still emitted whole: line
    boundaries are the only place code can be cut without corrupting it.

    The opening marker is not required to start the line. Real proposals
    embed fences inside Swift doc comments ("///   ```", SE-0065 and SE-0138
    on the real corpus), and those were the only two oversized chunks left
    when this required the part to start with the marker."""
    stripped = part.strip()
    if len(stripped) <= max_chars or stripped.count(_FENCE) != 2:
        return [part]

    lines = stripped.split("\n")
    if _FENCE not in lines[0] or _FENCE not in lines[-1] or len(lines) < 3:
        return [part]

    opening, closing = lines[0], lines[-1]
    inner = "\n".join(lines[1:-1])
    budget = max_chars - len(opening) - len(closing) - 2
    if budget <= 0:
        return [part]

    pieces: list[list[str]] = [[]]
    size = 0
    for line in inner.split("\n"):
        if pieces[-1] and size + len(line) + 1 > budget:
            pieces.append([])
            size = 0
        pieces[-1].append(line)
        size += len(line) + 1

    return ["\n".join([opening, *piece, closing]) for piece in pieces if piece]


def _heading_matches(body: str) -> list[re.Match[str]]:
    fence_ranges = _fence_ranges(body)
    return [
        m
        for m in _SECTION_HEADING_RE.finditer(body)
        if not _inside_any_fence(m.start(), fence_ranges)
    ]


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split body into (path, text) pairs on '##' through '######' headings;
    '' path for any preamble. path is the '>'-joined chain of ancestor
    headings down to the matched one ("Detailed design > Atomic Types"), so
    a chunk's header names the specific subsection it came from, not just
    its top-level '##' section. Headings below '##' are section boundaries
    too, not just '##' - measured on the real corpus, 1154 of 9664 chunks
    used to mix two or more distinctly-titled subsections into one chunk
    because only '##' was a boundary; this is what stops that.

    A heading line inside a fenced code block is not a heading. A heading
    line with no non-space title text is not a heading either; its line
    stays part of whichever section (or preamble) it falls under.
    """
    matches = _heading_matches(body)
    if not matches:
        return [("", body)] if body.strip() else []

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0 and body[: matches[0].start()].strip():
        sections.append(("", body[: matches[0].start()]))

    ancestors: dict[int, str] = {}
    for i, match in enumerate(matches):
        level = len(match.group(1))
        ancestors = {lvl: title for lvl, title in ancestors.items() if lvl < level}
        ancestors[level] = match.group(2)
        path = " > ".join(ancestors[lvl] for lvl in sorted(ancestors))

        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.append((path, body[start:end]))

    return sections


def chunk_body(body: str, max_chars: int = 1500, overlap: int = 200) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for heading, text in split_sections(body):
        for part in _split_section(text.strip(), max_chars, overlap):
            for piece in _split_oversized_fence(part, max_chars):
                stripped = piece.strip()
                if stripped and not _is_reference_only(heading, stripped):
                    chunks.append(Chunk(heading=heading, text=stripped, index=index))
                    index += 1
    return chunks
