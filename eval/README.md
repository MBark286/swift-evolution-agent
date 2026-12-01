# Evaluation

Every number this project reports is produced by a command in this directory, from a file in this
directory.
A claim with no command behind it does not belong in the README.

## Question sets

| File | Questions | Split field | What it is |
|---|---|---|---|
| `golden.jsonl` | 112 | `dev` (71), `heldout` (41) | Written against the corpus while building the system. |
| `golden_forum.jsonl` | 58 | `forum` | Real questions asked by Swift users, mapped onto the proposals that answer them. |

Both files use the same schema: `question`, `expected_se_numbers`, `type`, `expected_answer_sketch`,
`split`, and an optional `supporting_se_numbers`.

`expected_se_numbers` are the proposals an answer cannot do without, and are what recall@k and MRR
are measured on. `supporting_se_numbers` are the ones that complete an answer without being it, and
are reported separately. "Why are `Regex.firstMatch(in:)` and friends marked `throws`?" is answered
by SE-0350, which declares them throwing; SE-0351 and SE-0357 say where the errors come from.
Requiring all three scored a system that had found the answer at 2 out of 3, and requiring none of
them cannot tell a complete answer from a partial one.

A comparison question is not this shape. "What is the difference between `any` and `some`" needs
both of its proposals, so both stay required.
An empty `expected_se_numbers` marks a question the corpus cannot answer; those are excluded from
recall@k and MRR, and are what the abstention criterion is measured on.

`golden_forum.jsonl` carries three extra fields, which `load_golden_set` ignores:

- `source_topic_id` and `source_url`: the thread the question came from, so any mapping can be
  checked against what the person actually asked.
- `mapping_evidence`: how the question was tied to its proposals.
  `thread_cites` (3 rows) means a reply in the thread names the proposal, and `thread_cites_pitch`
  (1 row) that it names the pitch the proposal came from.
  `proposal_text` (46 rows) means the proposal itself was found to contain the answer.
  `out_of_corpus` (5) and `hard_negative` (3) mark the two kinds of unanswerable question: the
  second is one whose subject is in the corpus while its answer is not.
- `mapping_rechecked`: the mapping and the answer sketch were re-derived from the proposal sources a
  second time, independently of the pass that wrote them. That pass corrected 5 rows: two answer
  sketches that stated something their proposal does not say, two rows that named one proposal where
  the answer is spread over three, and one question labelled unanswerable that the corpus does
  answer.

Since then the set has been through two more rounds, described in `results/retrieval.md`: the 41
mappings retrieval already satisfies were attacked on the assumption that they are wrong, and all 41
held; and the 4 it misses completely were read by a person, who confirmed 3 and was unsure of the
fourth, which has been narrowed to the half of its question the corpus answers.

### Why the forum set exists

The golden set was written by someone reading the proposals, and it shows.
Measured with `eval.overlap`, the share of a question's content words that already appear in the
target proposal's opening sections is:

| Set | n | mean | median |
|---|---|---|---|
| `golden.jsonl` dev | 61 | 0.65 | 0.75 |
| `golden.jsonl` heldout | 35 | 0.69 | 0.80 |
| `golden_forum.jsonl` | 50 | 0.54 | 0.54 |

A held-out split protects against tuning on the questions.
It does not protect against the questions having been written in the vocabulary of their own answer,
which is why a recall figure on `golden.jsonl` is an upper bound rather than an estimate.

The forum set is smaller and more honest, and it has its own weaknesses, which any number measured
on it has to be reported with:

- 50 answerable questions means a confidence interval of roughly plus or minus 0.10 on recall.
- Only 4 of the 50 mappings are confirmed by the thread itself; the rest were established by reading
  the proposals.
- The distribution follows what people ask about, so concurrency and generics dominate and there are
  no version-lookup questions at all.

**The forum set is a test set.** Nothing is tuned against it, and per-question results on it are not
read while deciding a retrieval change. The day that happens it stops measuring anything and has to
be reported as burnt.

It has been measured once, and the run is in [results/retrieval.md](results/retrieval.md): recall@5
0.910 [0.820, 0.980] against 0.929 [0.843, 1.000] on the held-out golden questions.

## Labels

`labels/judge_labeling_set.jsonl` holds 71 real answers with the question, the excerpts the system
retrieved, and the verdict the judge recorded at the time.
`labels/judge_reference.jsonl` holds 213 reference judgments, one per answer and criterion, each
marked `unanimous` where every labeller agreed or `arbitrated` where they did not and a person
decided.

`cited` has no reference labels: it was taken away from the model judge on a single observed failure
rather than a measured rate.

175 of the 213 judgments are unanimous and were not re-read when the reference was assembled, so a
mistake every labeller shares would be a mistake the reference still contains. A random sample of 30
of those 175 was re-labelled from scratch, with the existing label withheld, and agreed with it 30
times out of 30. No errors in 30 draws puts the error rate in that block at roughly 10% or less with
95% confidence, which is a floor under how far the judge's measured TPR and TNR can be trusted, not
a clean bill of health.

That sample was first built without the identity header line that every excerpt carries, and 4 of
the 30 labels came back flipped - three of them Swift-version questions whose answer appears in the
header and nowhere in the proposal body. The header is not decoration around the excerpt; for a
version question it is the excerpt.

## Memory

`results/memory.md` is what the system weighs, measured inside the built image on Linux under a
512 MB limit, part by part, next to what each part is worth in recall. It is the measurement behind
any decision about where the app could be hosted. `python -m eval.memory_budget chunks.jsonl full` prints
the breakdown locally; the workflow `memory budget` runs every configuration under the limit.

## Commands

Each takes the chunk index built by the ingest step, and the proposal sources where noted.

Retrieval, with confidence intervals and a by-type breakdown:

```bash
python -m eval.bootstrap chunks.jsonl eval/golden.jsonl --split heldout
```

Comparing two configurations, paired on the questions they share:

```bash
python -m eval.bootstrap chunks.jsonl eval/golden.jsonl --save after.json
python -m eval.bootstrap chunks.jsonl eval/golden.jsonl --baseline before.json
```

Generation, split into the three buckets a score has to be read in, on the Mac since it runs the model.
`--vectors` loads the embeddings `ingest.embed` saved instead of computing them for ten minutes, and refuses ones computed from other chunks:

```bash
python -m eval.generation_eval chunks.jsonl eval/golden.jsonl --vectors chunks.vectors.npz --save before.json
python -m eval.generation_eval chunks.jsonl eval/golden.jsonl --vectors chunks.vectors.npz --baseline before.json
```

`--baseline` pairs the answers with a saved run by question.
It prints how many are byte for byte the same and which ones changed, and for each criterion how many answers passed it only in one of the two runs.
A change that must not move any answer has to show all of them identical.

How much of each question was already written in its own answer:

```bash
python -m eval.overlap eval/golden_forum.jsonl path/to/proposals --split forum
```

How far the judge can be trusted. `--source recorded` scores the stored verdicts and needs no model;
`--source rerun` calls the judge again, which is what any change to the judge has to be measured
with:

```bash
python -m eval.judge_validation
```

`--model` points it at a different model, and `results/judge.md` has the head-to-head: a 7B judge
clears the 0.80 bar on `correct` (0.88 / 0.95) and does not help on `grounded` (0.75 / 0.81), so
neither judge is adopted yet and the limit is known to be groundedness specifically.

What it prints by default, from the verdicts the judge recorded when the answers were labelled, and
the reason `abstained_correctly` is no longer asked of the model:

| Criterion | TPR | TNR |
|---|---|---|
| `grounded` | 0.67 (n=55) | 0.75 (n=16) |
| `correct` | 0.63 (n=52) | 0.74 (n=19) |
| `abstained_correctly`, asked of the model | 0.98 (n=61) | 0.00 (n=10) |
| `abstained_correctly`, decided mechanically | 1.00 (n=61) | 1.00 (n=10) |

Those are not the judge as it runs today. It now asks whether a question is answerable from the
excerpts rather than from the corpus, and `--source rerun` on the same model gives `grounded` 0.78 /
0.81 and `correct` 0.69 / 0.79 (`results/judge.md` has why the two differ). The README quotes the
re-run.

A judge that says "true" to everything scores a perfect TPR and measures nothing.
TNR is the column that catches it, and it is the one an accuracy figure hides.
