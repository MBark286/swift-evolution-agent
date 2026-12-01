# swift-evolution-agent

A small-model RAG system over the Swift Evolution proposal corpus, built to be measured: hybrid retrieval, cross-encoder reranking, cited answers from a 3B model running locally, and an evaluation harness that reports every figure with a confidence interval.
The agent stage, with tools, memory and guardrails, is the next step and is only partly started.

## Where it stands

Built: ingestion and chunking of the 551 proposals, hybrid retrieval (BM25 and dense embeddings fused with reciprocal rank fusion, then cross-encoder reranked), answer generation with citations, a judge that has itself been measured against hand-checked labels, and a local app that shows an answer next to the chunks it was written from.

In progress: tools.
The per-proposal table they look up, search within a single proposal, and a backend that can be offered tools are in place; the answer loop does not call them yet.

Not built yet: memory, guardrails.

## The number

On 50 questions taken from real threads on the Swift forums, recall@5 is **0.910** [0.820, 0.980] and MRR is 0.734 [0.631, 0.831]. Four of those questions also name proposals that complete an answer without being it, and the system finds one of those eight.

The same system scores 0.929 on this project's own held-out questions, and the difference is the point: those questions were written by someone reading the proposals, so they reuse the vocabulary of their own answer and put an upper bound on the system rather than an estimate of it. [eval/results/retrieval.md](eval/results/retrieval.md) is the run, [eval/README.md](eval/README.md) is the method, the weaknesses, and the command behind every figure here.

The judge that grades generated answers agrees with hand-checked labels at TPR 0.78 / TNR 0.81 on groundedness and 0.69 / 0.79 on correctness, over 71 answers, which is short of the 0.80 bar on both. Any generation score is worth exactly that much, and is reported with it.

## Running it

There is no hosted demo.
Retrieval alone needs about 590 MiB before the first request, more than the 512 MB a free hosting plan allows, and no answering model fits beside it there: [eval/results/memory.md](eval/results/memory.md) has the measurements.

The app runs on Apple Silicon only, because the model that answers, Llama-3.2-3B-Instruct at 4 bits, runs through MLX.
The first run downloads it, about 2 GB, and the two retrieval models.

```bash
poetry install
poetry run python -m ingest.fetch proposals
poetry run python -m ingest.build_index proposals chunks.jsonl
poetry run python -m ingest.embed chunks.jsonl
poetry run python -m serving.app
```

`ingest.build_index` also writes `chunks.proposals.jsonl`, one row per proposal with the header facts retrieval cannot rank: status, Swift version, authors, review managers, related proposals and sections.
It prints what that table holds.
`ingest.embed` computes the corpus embeddings once, which takes about ten minutes, and saves them next to the chunk index.
The app loads them from there and refuses to start if they were computed from other chunks, so it never embeds the corpus itself.
It then serves one page at http://127.0.0.1:8000: a question, the answer with each citation linked to the chunk it cites, and a panel with the abstention decision and every retrieved chunk with its reranker score.
On an M1 with the models already downloaded it is ready in about seven seconds, and over nine questions an answer took 14 to 22 seconds, of which retrieval was under 3.

## License

The code is released under the [MIT License](LICENSE).
The Swift Evolution proposals are not part of this repository: `ingest.fetch` downloads them from [swiftlang/swift-evolution](https://github.com/swiftlang/swift-evolution), where they are published under the Apache License 2.0 by Apple Inc. and the Swift project authors.
The evaluation files in `eval/` and the test fixtures quote short excerpts of those proposals, and the forum question sets link each question to the thread on [forums.swift.org](https://forums.swift.org) it was taken from.

Built with AI coding assistance; the design decisions and the review of every change are mine.
