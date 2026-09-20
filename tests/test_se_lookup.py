"""extract_se_numbers(): pure regex extraction, no model, no network."""

from __future__ import annotations

from retrieval.se_lookup import extract_se_numbers


def test_extracts_canonical_hyphenated_form() -> None:
    assert extract_se_numbers("What does SE-0296 introduce to Swift?") == [296]


def test_extracts_form_with_no_hyphen() -> None:
    assert extract_se_numbers("What does SE0296 introduce?") == [296]


def test_extracts_form_with_space_instead_of_hyphen() -> None:
    assert extract_se_numbers("What does SE 0296 introduce?") == [296]


def test_extracts_form_with_no_leading_zeros() -> None:
    assert extract_se_numbers("what about se296") == [296]


def test_extracts_short_number_without_padding_to_four_digits() -> None:
    assert extract_se_numbers("SE-1") == [1]


def test_is_case_insensitive() -> None:
    assert extract_se_numbers("se-0296") == [296]
    assert extract_se_numbers("Se-0296") == [296]


def test_extracts_multiple_distinct_numbers_in_first_appearance_order() -> None:
    query = "How does SE-0427 (noncopyable generics) relate to SE-0437?"
    assert extract_se_numbers(query) == [427, 437]


def test_deduplicates_repeated_mentions() -> None:
    query = "SE-0296 and SE-0296 again"
    assert extract_se_numbers(query) == [296]


def test_returns_empty_list_when_no_number_is_named() -> None:
    assert extract_se_numbers("Which Swift version shipped async/await?") == []


def test_does_not_false_positive_on_words_starting_with_se() -> None:
    assert extract_se_numbers("What section discusses this?") == []
    assert extract_se_numbers("How does this compare to Rust's borrow checker?") == []


def test_does_not_match_a_bare_number_without_an_se_prefix() -> None:
    assert extract_se_numbers("What changed in Swift 5.5?") == []
