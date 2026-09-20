"""Extract literal SE-proposal-number references from free text.

BM25 and dense embeddings both treat "SE-0296" as ordinary text: BM25
tokenizes on non-alphanumeric characters, splitting it into "se" and
"0296", and a proposal's own body almost never contains its own number -
measured on the real corpus, 0 of SE-0296's 46 chunks mention "0296"; only
other proposals that cite it in passing do. Dense embeddings have no
notion that a digit string is an identifier at all. A query that names a
proposal directly needs an exact-match path neither search strategy gives
it - see HybridRetriever.search(), which uses extract_se_numbers() to
guarantee a named proposal's chunks reach the reranker.
"""

from __future__ import annotations

import re

_SE_NUMBER_RE = re.compile(r"\bSE-?\s*0*(\d{1,4})\b", re.IGNORECASE)


def extract_se_numbers(query: str) -> list[int]:
    """Distinct SE numbers named in query, in first-appearance order.
    Matches SE-0296, SE0296, SE 0296, se296 - any spacing/hyphen/leading-
    zero variant, as long as "SE" directly precedes the digits."""
    seen: dict[int, None] = {}
    for match in _SE_NUMBER_RE.finditer(query):
        seen.setdefault(int(match.group(1)), None)
    return list(seen)
