"""How much of a question is already written in the proposal that answers it.

Run as: python -m eval.overlap <golden.jsonl> <proposals_dir> [--split S]

A question written by someone who has just read a proposal tends to reuse its
words, and a retriever that matches words then looks better than it is. This
measures that directly: the share of a question's content words that already
appear in the target proposal's opening sections, which is where a proposal
states what it is about.

It is a property of the question set, not of the retriever, and it is the
number that decides how much a recall figure can be trusted - a set that
scores high on it puts an upper bound on the system, not an estimate.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from eval.retrieval_eval import GoldenQuestion, load_golden_set

# Function words and question scaffolding carry no retrieval signal: counting
# them would put a floor under every question's score regardless of wording.
STOP_WORDS = frozenset(
    """a an the is are was were be been being do does did doesn don can could should would
    i my me we our you your it its this that these those of to in on for with from as at by
    and or not no why what how when where which who whose there than then so if but into out
    about like get got have has had will just also any some more most other same such only
    own too very between within without here s t swift""".split()
)
WORD = re.compile(r"[a-z][a-z0-9]+")
# A proposal states its subject before it states its design; matching against
# the whole file would count vocabulary the asker could not have borrowed.
LEAD_END = re.compile(r"^##\s+(proposed solution|detailed design)", re.IGNORECASE | re.MULTILINE)
LEAD_FALLBACK_CHARS = 6000


def content_words(question: str) -> set[str]:
    """The words of a question that a retriever could actually match on."""
    words = {w for w in WORD.findall(question.lower()) if w not in STOP_WORDS}
    return {w for w in words if not re.fullmatch(r"se\d*|\d+", w)}


def proposal_lead(path: Path) -> set[str]:
    """The vocabulary of a proposal's introduction and motivation."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    end = LEAD_END.search(text)
    return set(
        WORD.findall(text[: end.start()].lower() if end else text[:LEAD_FALLBACK_CHARS].lower())
    )


def proposal_path(proposals_dir: Path, se_number: int) -> Path:
    matches = sorted(proposals_dir.glob(f"{se_number:04d}-*.md"))
    if len(matches) != 1:
        raise FileNotFoundError(f"{len(matches)} proposal files for SE-{se_number:04d}")
    return matches[0]


def question_overlap(question: GoldenQuestion, proposals_dir: Path) -> float | None:
    """None when the question has no target proposal or no content words."""
    words = content_words(question.question)
    if not words or not question.expected_se_numbers:
        return None
    vocabulary: set[str] = set()
    for se_number in question.expected_se_numbers:
        vocabulary |= proposal_lead(proposal_path(proposals_dir, se_number))
    return len(words & vocabulary) / len(words)


def summarize(questions: list[GoldenQuestion], proposals_dir: Path) -> dict[str, float]:
    values = [v for q in questions if (v := question_overlap(q, proposals_dir)) is not None]
    if not values:
        return {"n": 0, "mean": 0.0, "median": 0.0, "max": 0.0}
    values.sort()
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "median": values[len(values) // 2],
        "max": values[-1],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden_path", type=Path)
    parser.add_argument("proposals_dir", type=Path, help="directory of NNNN-slug.md proposal files")
    parser.add_argument("--split", default=None, help="dev, heldout, forum; omit for all")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    questions = load_golden_set(args.golden_path, args.split)
    stats = summarize(questions, args.proposals_dir)
    print(f"{args.golden_path.name} [{args.split or 'all'}]")
    print(f"  questions with a target proposal: {stats['n']:.0f}")
    print("  content words already in the proposal lead:")
    print(f"    mean   {stats['mean']:.2f}")
    print(f"    median {stats['median']:.2f}")
    print(f"    max    {stats['max']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
