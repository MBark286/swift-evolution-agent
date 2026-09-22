# swift-evolution-agent

A reference implementation of a small-model agent over the Swift Evolution proposal corpus: hybrid retrieval, reranking, real tools, explicit memory, guardrails, and an evaluation harness that produces numbers.

## Where it stands

Built: ingestion and chunking of the 551 proposals, hybrid retrieval (BM25 and dense embeddings fused with reciprocal rank fusion, then cross-encoder reranked), answer generation with citations, and a judge that has itself been measured against hand-checked labels.

Not built yet: tools, memory, guardrails, serving.

## The number

On 50 questions taken from real threads on the Swift forums, recall@5 is **0.910** [0.820, 0.980] and MRR is 0.734 [0.631, 0.831]. Four of those questions also name proposals that complete an answer without being it, and the system finds one of those eight.

The same system scores 0.929 on this project's own held-out questions, and the difference is the point: those questions were written by someone reading the proposals, so they reuse the vocabulary of their own answer and put an upper bound on the system rather than an estimate of it. [eval/results/retrieval.md](eval/results/retrieval.md) is the run, [eval/README.md](eval/README.md) is the method, the weaknesses, and the command behind every figure here.

The judge that grades generated answers agrees with hand-checked labels at TPR 0.67 / TNR 0.75 on groundedness and 0.63 / 0.74 on correctness. Any generation score is worth exactly that much, and is reported with it.
