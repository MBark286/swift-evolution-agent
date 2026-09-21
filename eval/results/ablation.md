# Four mechanisms that were shipped without a measurement

Each of these was added to retrieval because an argument or a single example said it should help.
None of them was ever measured on its own. This is that measurement: one run per mechanism with it
switched off, everything else at production settings, paired against the production run question by
question on the dev split (62 answerable questions, k=5, 3000 bootstrap resamples, seed 0).

Paired, because the same questions answer both configurations, so the variance between questions
cancels and what is left is the change.

## Result

| Switched off | recall@5 | delta, 95% CI | MRR | delta, 95% CI | Verdict |
|---|---|---|---|---|---|
| nothing (production) | 0.903 | - | 0.837 | - | - |
| pool cap per proposal | 0.903 | +0.000 [+0.000, +0.000] | 0.845 | +0.009 [+0.000, +0.026] | no measured effect |
| `se_lookup` | 0.887 | -0.016 [-0.048, +0.000] | 0.831 | -0.005 [-0.016, +0.000] | no measured effect |
| bge query prefix | 0.887 | -0.016 [-0.048, +0.000] | 0.824 | -0.013 [-0.048, +0.008] | no measured effect |

Hierarchical heading paths in the chunk section names are the fourth mechanism and are not in this
table. Switching them off changes the indexed text, so it needs a re-chunk and a full re-embed of
the corpus rather than a different retrieval setting, and it has not been run.

## Question by question

Aggregates on 62 questions hide how few questions actually moved, so here is every one that did:

| Switched off | questions whose recall changed | questions whose rank changed |
|---|---|---|
| pool cap per proposal | none | 2, both improved: 0.50 to 1.00 and 0.20 to 0.25 |
| `se_lookup` | 1 lost: "How does SE-0252 build on SE-0195?" | the same one, 0.33 to 0.00 |
| bge query prefix | 1 lost, on opaque types | 3, one better, one unchanged in recall, one lost |

The one question `se_lookup` carries is an SE-numbered question, which is precisely what it was
built for, and the whole of its measured contribution is that single question.

Switching the pool cap off did not cost a single question and moved two of them up the ranking. That
is the opposite of what the cap was added to do.

## What this can and cannot say

The dev split has 62 answerable questions, so one question is worth 0.016 of recall. This study
cannot see anything smaller than one question, and every interval above is consistent with an effect
of up to about three questions in either direction. "No measured effect" here means "not worth more
than roughly 3 questions in 62", not "worth nothing".

Predictions were written before the run, and one of them was wrong:

- The pool cap was expected to cost a little recall when removed. It cost exactly none, and MRR went
  up by 0.009 without it.
- `se_lookup` was expected to be worth about one question. It was worth one question.
- The bge query prefix had no prior evidence either way. It is worth one question, inside the
  interval.

## What follows

- **Pool cap per proposal** (`_diverse_pool`, `max_chunks_per_proposal`, and the `branch_depth` that
  was added alongside it): the only mechanism here that both fails to show an effect and carries
  real complexity, and the one whose removal made MRR go up rather than down. It was introduced
  against a measured failure on one query, where a single proposal filled 52 of 60 pool slots, and
  the grouping step that keeps one result per proposal may already be covering that case at the
  output. Removing it is a retrieval change and needs its own PR and its own measurement, including
  what happens to `branch_depth`, which exists because of it. It is not removed here.
- **`se_lookup`**: kept for now, and superseded by the `get_proposal` tool, after which it goes.
- **bge query prefix**: kept. It is one string constant, so there is nothing to simplify by removing
  it, and the model it is written for was trained with it.

`ablation_rows.json` holds every configuration's per-question results, so any of these comparisons
can be recomputed without re-running retrieval.
