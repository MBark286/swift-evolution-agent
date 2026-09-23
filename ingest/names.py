"""Fold the names people are written under into the forms a lookup matches.

Pure functions over strings; none of them raises. The proposal table keys a
person by GitHub handle, because the corpus writes one person several ways:
"Doug Gregor" and "Douglas Gregor", "Boris Bügling" and "Boris Buegling",
"Konrad 'ktoso' Malawski" and "Konrad Malawski". Every author and review
manager link in the corpus is a GitHub profile.

- fold_name: NFKD with accents removed, casefolded, typographic quotes as
  ASCII quotes, whitespace collapsed. "Boris Bügling" is "boris bugling".
- split_nickname: a quoted or parenthesised nickname taken out of a name.
- handle_from_url: the lowercased handle of a GitHub profile URL, or None
  when the URL is not one.
- name_forms: the folded name without its nickname, then each nickname.
"""

from __future__ import annotations

import re
import unicodedata

_TYPOGRAPHIC_QUOTES = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "′": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "″": '"',
    }
)
# A nickname is in parentheses, "Diana Ma (taylorswift)", or in quotes that
# stand apart from the words around them, "Konrad 'ktoso' Malawski", so an
# apostrophe inside a surname such as O'Brien is never read as a quote.
_NICKNAME_RE = re.compile(r"""\(([^()]*)\)|(?:(?<=\s)|^)(["'])([^"']+)\2(?=\s|$)""")
_GITHUB_PROFILE_RE = re.compile(r"^https?://(?:www\.)?github\.com/([^/?#\s]+)/?$", re.IGNORECASE)
_HANDLE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,38}$")


def fold_name(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.translate(_TYPOGRAPHIC_QUOTES))
    unaccented = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(unaccented.casefold().split())


def split_nickname(name: str) -> tuple[str, list[str]]:
    """("Konrad Malawski", ["ktoso"]) for "Konrad 'ktoso' Malawski". Quotes
    and a leading "@" are stripped from a nickname: "Diana Ma (“Taylor
    Swift”)" gives "Taylor Swift" and "Jorge Revuelta (@minuscorp)" gives
    "minuscorp". A name that is nothing but a nickname is returned whole."""
    text = name.translate(_TYPOGRAPHIC_QUOTES)
    nicknames: list[str] = []
    for match in _NICKNAME_RE.finditer(text):
        inner = match.group(1) if match.group(1) is not None else match.group(3)
        nickname = inner.strip().strip("\"'").strip().lstrip("@").strip()
        if nickname:
            nicknames.append(nickname)
    rest = " ".join(_NICKNAME_RE.sub(" ", text).split())
    if not rest:
        return " ".join(name.split()), []
    return rest, nicknames


def handle_from_url(url: str | None) -> str | None:
    """ "douggregor" for https://github.com/DougGregor/: case and a trailing
    slash never make two people of one."""
    if url is None:
        return None
    match = _GITHUB_PROFILE_RE.match(url.strip())
    if not match:
        return None
    handle = match.group(1).lower()
    return handle if _HANDLE_RE.match(handle) else None


def name_forms(name: str) -> list[str]:
    """The folded name without its nickname first, then each folded nickname,
    without repeats or empty forms."""
    rest, nicknames = split_nickname(name)
    forms: list[str] = []
    for form in (fold_name(rest), *(fold_name(n) for n in nicknames)):
        if form and form not in forms:
            forms.append(form)
    return forms
