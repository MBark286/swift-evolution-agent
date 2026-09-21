"""Binary-rubric LLM judge: grades one generated answer on four criteria against
the retrieved excerpts and the golden set's expected-answer sketch.

Binary only, never a 1-5 scale (this project's non-negotiable). An
unparseable or missing verdict line defaults to false - the judge must earn
a "true", not be given the benefit of the doubt. This judge itself must be
validated against hand labels before it means anything; that measurement
is eval/judge_validation.py, and is what removed ABSTAINED_CORRECTLY from
the model's job.

CITED is deliberately not an LLM judgment: on real generations, the model
judge marked a well-formed [SE-NNNN, "Section"] citation as CITED: true even
when that SE number was never among the retrieved chunks - a fluent citation
to content the system never saw, which the small local model reached for
from its own pretrained knowledge instead of the excerpts. check_citations()
verifies this mechanically (regex + set membership against the chunks
actually retrieved) instead of asking the judge to catch its own model's
hallucination.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from agent.backends.base import LLMBackend, Message
from agent.prompts import format_excerpt
from retrieval.dense import ChunkRecord

_JUDGE_SYSTEM_PROMPT = """You are grading one answer from a question-answering \
system about Swift Evolution proposals. You will be given the question, the \
excerpts the system had access to, a human-written expected answer sketch \
(for comparison only, not exact wording), whether the question is \
answerable from the excerpts, and the system's actual answer.

Judge each of the two criteria strictly as true or false - never use a \
numeric scale. Respond with exactly two lines, in this exact format and \
no other text:
GROUNDED: true or false
CORRECT: true or false

Criteria:
- GROUNDED: every factual claim in the answer is supported by the \
excerpts - not outside knowledge, not invented.
- CORRECT: the answer's content matches the expected answer sketch."""

_VERDICT_LINE_RE = re.compile(
    r"^(GROUNDED|CORRECT)\s*:\s*(true|false)\s*$",
    re.IGNORECASE,
)

_CITATION_RE = re.compile(r'\[SE-(\d{4}),\s*"[^"]+"\]')
# The system prompt tells the answering model to say "I don't know" when the
# excerpts do not support an answer, so an abstention is detectable directly.
_ABSTENTION_RE = re.compile(r"\bi\s+do\s?n'?t\s+know\b", re.IGNORECASE)


@dataclass(frozen=True)
class JudgeVerdict:
    grounded: bool
    correct: bool
    cited: bool | None
    abstained_correctly: bool

    def score(self) -> tuple[int, int]:
        """(criteria passed, criteria that applied).

        Summing four booleans punishes an answer for doing the right thing.
        Measured on the real corpus: of 9 unanswerable questions, 8 abstained
        correctly, and every one of them was scored against a criterion it
        cannot satisfy, since an abstention has no source to cite. `cited` is
        None there and the denominator shrinks with it, so those answers are
        scored out of 3 rather than out of 4."""
        applicable = [
            v
            for v in (self.grounded, self.correct, self.cited, self.abstained_correctly)
            if v is not None
        ]
        return sum(applicable), len(applicable)


def answerable_from_excerpts(
    expected_se_numbers: Sequence[int], chunks: Sequence[ChunkRecord]
) -> bool:
    """Whether the excerpts in front of the model could answer the question.

    Not the same thing as whether the corpus can. A question the golden set
    calls answerable is only answerable *here* if retrieval actually put one of
    its expected proposals in the excerpts, and often it does not: of the 9
    labelled answers that refused an answerable question, 3 were questions
    whose expected proposal never reached the excerpts. Grading those against
    the golden set's `is_answerable` blames the generator for a retrieval miss,
    and marks as a generation failure the one case where refusing was right.

    Every criterion that asks "should this answer have abstained, and does it
    have a source to cite" takes this, not the golden flag."""
    return bool(set(expected_se_numbers) & {c.se_number for c in chunks})


def build_judge_messages(
    question: str,
    answer: str,
    chunks: list[ChunkRecord],
    expected_answer_sketch: str,
    answerable: bool,
) -> list[Message]:
    """`answerable` is answerable *from these excerpts*, which is what the
    question in the prompt has always claimed to ask."""
    excerpts = "\n\n".join(format_excerpt(c) for c in chunks) or "(no excerpts retrieved)"
    user_content = (
        f"Question: {question}\n\n"
        f"Excerpts given to the system:\n{excerpts}\n\n"
        f"Expected answer sketch: {expected_answer_sketch}\n\n"
        f"Is this question answerable from the excerpts? "
        f"{'yes' if answerable else 'no'}\n\n"
        f"System's answer:\n{answer}"
    )
    return [
        Message(role="system", content=_JUDGE_SYSTEM_PROMPT),
        Message(role="user", content=user_content),
    ]


def parse_verdict(text: str) -> JudgeVerdict:
    """Missing or unparseable criteria default to false: the judge must state
    "true" explicitly, never be assumed to mean it. cited and
    abstained_correctly always start False here - neither is asked of the
    LLM; judge() sets them via check_citations() and check_abstention()."""
    values: dict[str, bool] = {}
    for line in text.splitlines():
        match = _VERDICT_LINE_RE.match(line.strip())
        if match:
            values[match.group(1).upper()] = match.group(2).lower() == "true"
    return JudgeVerdict(
        grounded=values.get("GROUNDED", False),
        correct=values.get("CORRECT", False),
        cited=False,
        abstained_correctly=False,
    )


def check_abstention(answer: str, answerable: bool) -> bool:
    """abstained_correctly, decided mechanically rather than asked of the model.

    Measured against 71 answers whose contested labels were arbitrated by
    hand, the model judge scored TPR 0.98 / TNR 0.00 on this criterion: it
    never once recognised a wrong abstention. It passed an answer that
    invented "[SE-0341]" for a question the corpus cannot answer - the
    precise failure abstention exists to catch - and it passed answers that
    refused questions the excerpts did answer. A criterion that is always
    true carries no information and, worse, reports the abstention
    behaviour as healthy while it is failing.

    There is nothing to judge here: the answering model is instructed to
    say "I don't know", so whether it abstained is observable, and whether
    that was right is then boolean against `answerable`. Against the same
    arbitrated reference this scores TPR 1.00 / TNR 1.00.

    `answerable` is answerable_from_excerpts(), not the golden set's flag: an
    answer that refuses a question whose proposal retrieval never found has
    abstained correctly, and calling that a generation failure hides the
    retrieval miss behind it.

    It counts "I don't know" as an abstention even when the same answer
    then gives the content - 7 of those 71 answers do exactly that. Model
    labellers split on them; human arbitration sided with this reading on
    all 7. An answer that misreports its own confidence is a failed
    abstention whatever else it contains."""
    abstained = bool(_ABSTENTION_RE.search(answer))
    return abstained != answerable


def check_citations(answer: str, chunks: list[ChunkRecord], answerable: bool = True) -> bool | None:
    """True only if the answer cites at least one source in the required
    [SE-NNNN, "Section"] format, and every SE number it cites was actually
    among the retrieved chunks. A well-formed citation to content the system
    never saw is a hallucination wearing the right shape, not a citation.

    None - not applicable - when the answer rightly abstains because the
    excerpts do not support an answer: there is no source to cite for the
    absence of one, and scoring that as a failure punished 8 of 9 correct
    abstentions on the real corpus."""
    if not answerable and _ABSTENTION_RE.search(answer):
        return None
    cited = {int(n) for n in _CITATION_RE.findall(answer)}
    if not cited:
        return False
    retrieved = {c.se_number for c in chunks if c.se_number is not None}
    return cited.issubset(retrieved)


def judge(
    backend: LLMBackend,
    question: str,
    answer: str,
    chunks: list[ChunkRecord],
    expected_answer_sketch: str,
    expected_se_numbers: Sequence[int],
) -> JudgeVerdict:
    """Takes the golden set's expected proposals rather than a bare
    answerable flag, so that what the excerpts actually contain decides the
    two mechanical criteria and the judge cannot be asked the wrong question."""
    answerable = answerable_from_excerpts(expected_se_numbers, chunks)
    messages = build_judge_messages(question, answer, chunks, expected_answer_sketch, answerable)
    response = backend.generate(messages)
    verdict = parse_verdict(response.content)
    return replace(
        verdict,
        cited=check_citations(answer, chunks, answerable),
        abstained_correctly=check_abstention(answer, answerable),
    )
