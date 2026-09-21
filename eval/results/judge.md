# How much the judge can be trusted, and whether a bigger one helps

Both models judged the same 71 answers with the same prompt, scored against the same 213 reference
judgments in `eval/labels/`. The answering model in the system stays Llama-3.2-3B; this is only
about what grades it.

```bash
python -m eval.judge_validation --source rerun
python -m eval.judge_validation --source rerun --model mlx-community/Qwen2.5-7B-Instruct-4bit
```

## Result

| Criterion | Llama-3.2-3B-4bit | Qwen2.5-7B-Instruct-4bit | Bar |
|---|---|---|---|
| `grounded` | TPR 0.78 / TNR 0.81 | TPR 0.75 / TNR 0.81 | 0.80 / 0.80 |
| `correct` | TPR 0.69 / TNR 0.79 | **TPR 0.88 / TNR 0.95** | 0.80 / 0.80 |

The bigger model buys one criterion, not two. On `correct` it is a different class of judge: it
agrees with the reference on 88% of the answers the reference calls correct and on 95% of the ones
it calls wrong, where the 3B was at 0.69 and 0.79. On `grounded` it is not better at all, and is
slightly worse on TPR.

So `correct` clears the bar and `grounded` does not, which means neither judge is adopted yet under
the rule that both criteria must clear 0.80. What has changed is that the limit is now known to be
groundedness specifically, not the judge in general.

`abstained_correctly` is not in the table because no model decides it. It is mechanical, and against
the reference it scores TPR 1.00 / TNR 1.00, where asking the model gave TPR 0.98 / TNR **0.00**.

## Part of the gain was not the model

The figures recorded with the labels, before `judge()` started deriving answerability from the
excerpts, were `grounded` 0.67 / 0.75 and `correct` 0.63 / 0.74 for the 3B. Re-running the same 3B
with the current code gives 0.78 / 0.81 and 0.69 / 0.79.

That is why both models were re-run rather than comparing the 7B against the stored numbers:
roughly half of what a naive comparison would have credited to the bigger model is the smaller one
being asked a better question.

## A stale corner of the reference

`abstained_correctly` used to ask whether the corpus can answer a question. It now asks whether the
excerpts in front of the model could. The two differ on exactly the answers where retrieval missed,
and 6 of the 71 are in that position: 4, 6, 30, 35, 44 and 68.

Their reference labels answer the older question, so scoring a re-run against them measures a
definition change rather than a judge. `eval.judge_validation` says so instead of printing a rate
that looks like a regression. Three of the six are answers that refused a question their excerpts
could not answer, which the old labels call a failure and the current rule calls correct; the other
three answered confidently from excerpts that did not contain the proposal, which the old labels
call correct and the current rule calls a failed abstention. The current rule is right in all six,
which is the argument for re-deriving those labels rather than for reverting the rule.

## What not to do next

Do not tune the `grounded` prompt against these 213 judgments. That is how the CORRECT wording got
its apparent gain, and why it was reverted before being committed. Closing the gap honestly needs
the labels split into a tuning half and a verification half first, the same way the golden set is
split.
