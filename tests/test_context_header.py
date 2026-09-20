"""context_header(): the identity line named-proposal retrieval depends on
(see retrieval.se_lookup) - pure formatting, no model, no network."""

from __future__ import annotations

from retrieval.dense import ChunkRecord, context_header


def _record(
    se_number: int | None,
    section: str,
    title: str | None = None,
    status: str | None = None,
    swift_version: str | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        se_number=se_number,
        filename="x.md" if se_number is None else f"{se_number:04d}-x.md",
        title=title,
        section=section,
        chunk_index=0,
        text="irrelevant for this test",
        status=status,
        swift_version=swift_version,
    )


def test_full_header_with_every_field_present() -> None:
    record = _record(
        296, "Introduction", title="Async/await", status="implemented", swift_version="5.5"
    )

    assert (
        context_header(record) == "SE-0296 — Async/await | implemented | Swift 5.5 | Introduction"
    )


def test_omits_title_when_missing() -> None:
    record = _record(296, "Introduction")

    assert context_header(record) == "SE-0296 | Introduction"


def test_omits_status_and_version_independently_when_missing() -> None:
    record = _record(296, "Introduction", title="Async/await")

    assert context_header(record) == "SE-0296 — Async/await | Introduction"


def test_falls_back_to_unknown_when_se_number_is_missing() -> None:
    record = _record(None, "Introduction")

    assert context_header(record) == "unknown | Introduction"


def test_falls_back_to_introduction_when_section_is_empty() -> None:
    record = _record(296, "", title="Async/await")

    assert context_header(record) == "SE-0296 — Async/await | Introduction"


def test_zero_pads_the_se_number_to_four_digits() -> None:
    record = _record(1, "Introduction", title="Keywords as argument labels")

    assert context_header(record).startswith("SE-0001 — Keywords as argument labels")
