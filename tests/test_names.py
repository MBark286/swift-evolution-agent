"""ingest.names: the forms a person lookup matches, folded from names and GitHub links."""

from __future__ import annotations

import pytest

from ingest.names import fold_name, handle_from_url, name_forms, split_nickname


@pytest.mark.parametrize(
    ("written", "folded"),
    [
        ("Boris Bügling", "boris bugling"),
        ("Alexis Laferrière", "alexis laferriere"),
        ("Johannes Weiß", "johannes weiss"),
        ("  Doug \t Gregor ", "doug gregor"),
        ("Jane O’Brien", "jane o'brien"),
    ],
)
def test_a_name_folds_without_accents_case_or_typographic_quotes(written: str, folded: str) -> None:
    assert fold_name(written) == folded


@pytest.mark.parametrize(
    ("written", "rest", "nicknames"),
    [
        ("Konrad 'ktoso' Malawski", "Konrad Malawski", ["ktoso"]),
        ("Diana Ma (“Taylor Swift”)", "Diana Ma", ["Taylor Swift"]),
        ("Diana Ma (taylorswift)", "Diana Ma", ["taylorswift"]),
        ("Jorge Revuelta (@minuscorp)", "Jorge Revuelta", ["minuscorp"]),
        ("Doug Gregor", "Doug Gregor", []),
    ],
)
def test_a_quoted_or_parenthesised_nickname_is_taken_out_of_the_name(
    written: str, rest: str, nicknames: list[str]
) -> None:
    assert split_nickname(written) == (rest, nicknames)


def test_an_apostrophe_inside_a_name_is_not_a_quote() -> None:
    assert split_nickname("D'Angelo O'Brien") == ("D'Angelo O'Brien", [])


def test_a_name_that_is_only_a_nickname_is_kept_whole() -> None:
    assert split_nickname("(anonymous)") == ("(anonymous)", [])


def test_the_forms_of_a_name_are_the_folded_name_then_each_nickname() -> None:
    assert name_forms("Konrad 'ktoso' Malawski") == ["konrad malawski", "ktoso"]
    assert name_forms("Diana Ma (“Taylor Swift”)") == ["diana ma", "taylor swift"]
    assert name_forms("Chéyo Jiménez") == ["cheyo jimenez"]
    assert name_forms("   ") == []


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/DougGregor",
        "https://github.com/DougGregor/",
        "https://github.com/douggregor",
        "http://www.github.com/DougGregor",
    ],
)
def test_case_and_a_trailing_slash_give_one_handle(url: str) -> None:
    """SE-0408 links https://github.com/DougGregor/, SE-0279
    https://github.com/douggregor, and 131 files https://github.com/DougGregor."""
    assert handle_from_url(url) == "douggregor"


@pytest.mark.parametrize(
    "url",
    [
        None,
        "https://gitlab.com/douggregor",
        "https://github.com/swiftlang/swift",
        "https://github.com/-leading-hyphen",
        "https://github.com/" + "a" * 40,
        "mailto:someone@example.com",
    ],
)
def test_a_url_that_is_not_a_github_profile_has_no_handle(url: str | None) -> None:
    assert handle_from_url(url) is None
