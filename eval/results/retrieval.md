# Retrieval, measured

Hybrid retrieval (BM25 + dense, fused with RRF, cross-encoder reranked), k=5, over a corpus of
11493 chunks. Intervals are 95% percentile bootstrap, 3000 resamples, seed 0, from `eval.bootstrap`.

```bash
python -m eval.bootstrap chunks.jsonl eval/golden_forum.jsonl --split forum
python -m eval.bootstrap chunks.jsonl eval/golden.jsonl --split heldout
```

## The headline

| Question set | n | recall@5 | MRR |
|---|---|---|---|
| `golden_forum.jsonl`, real user questions | 50 | **0.873** [0.787, 0.950] | 0.734 [0.631, 0.831] |
| `golden.jsonl` held out | 35 | 0.929 [0.843, 1.000] | 0.836 [0.721, 0.936] |
| `golden.jsonl` dev | 62 | 0.903 [0.823, 0.968] | 0.837 [0.751, 0.914] |

The forum number is the one to quote. The other two are an upper bound, for the reason set out in
`eval/README.md`: those questions were written by someone reading the proposals, and they reuse
their vocabulary (0.65 and 0.69 of a question's content words already appear in its own answer,
against 0.54 for the forum questions).

This run was predicted to come out below the held-out 0.929 before it was run, and it did, by
0.056 on recall and by 0.102 on MRR. The two intervals overlap, so on these sample sizes the gap is
visible but not established: what is established is that the held-out figure is not a safe estimate
of performance on questions the system did not have a hand in writing.

MRR falls further than recall@5. The system still finds the right proposal within five results
about as often, but it ranks it first less often, which is what a question phrased in someone
else's words costs.

## By question type

| Type | n | recall@5, forum | n | recall@5, held out |
|---|---|---|---|---|
| identify | 26 | 0.853 [0.718, 0.962] | 10 | 1.000 [1.000, 1.000] |
| lookup | 21 | 0.905 [0.786, 1.000] | 12 | 0.833 [0.583, 1.000] |
| comparison | 3 | 0.833 [0.500, 1.000] | 5 | 0.900 [0.700, 1.000] |
| version | 0 | not present | 8 | 1.000 [1.000, 1.000] |

`identify` is where the two sets disagree most, and it is the type whose forum questions look least
like their answers: a person who does not know which proposal they need describes a symptom, an
error message, or a piece of code that will not compile. The held-out `identify` questions name the
feature.

The forum set has no `version` questions. Nobody on the forum asks "which Swift version shipped
this" in those words, so that type is measured on the golden set only, and its 1.000 is on 8
questions.

Unanswerable questions are not in this table: they have no proposal to rank. What the system does
with them is a generation measurement, in `eval.generation_eval`.

## The saved runs

`forum_run.json`, `heldout_run.json` and `dev_run.json` hold this run's per-question results. They
are what a later configuration is paired against, so that a comparison measures the change rather
than the spread of the question set:

```bash
python -m eval.bootstrap chunks.jsonl eval/golden.jsonl --split dev \
    --baseline eval/results/dev_run.json
```

## What this run does not establish

- 50 answerable questions give an interval about 0.16 wide. A change worth less than that cannot be
  detected here.
- 46 of the 50 mappings were established by reading the proposals rather than by the thread naming
  one. A mapping that is wrong makes the system look worse than it is, and one that is too generous
  makes it look better. Both directions have now been checked, and the number above survived:

  - The 41 rows retrieval satisfies are the ones where an error would inflate the score, and only
    inflate it if the mapping and the retriever were wrong in the same way. Each was attacked on the
    assumption that it is wrong, with the corpus searched for a better proposal before the row was
    allowed to stand. All 41 stood.
  - The 4 rows retrieval misses completely are the ones where an error would depress the score.
    A person read them against the proposals: SE-0302 for what `Sendable` means, SE-0271 for
    shipping resources in a package and SE-0343 for the isolation of top-level code are confirmed.
    The fourth, SE-0265 for subscripting a `String` by `Int`, is a question the corpus only half
    answers - it proposed the offset-based alternative and was returned for revision, but nothing in
    the corpus says why `String` has no integer subscript. Its sketch now says so, and the row
    stays a miss.

  So none of the 9 rows retrieval did not fully satisfy was found to be mislabelled, and recall@5
  stays 0.873 rather than moving up.
- The forum set is a test set. It has been measured once. Reading its per-question results while
  deciding a retrieval change would turn it into another dev set, and the number above would stop
  meaning anything.
