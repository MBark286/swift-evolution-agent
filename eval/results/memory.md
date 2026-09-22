# What the system weighs, measured where it will run

Every figure here comes from `eval.memory_budget` running inside the built Docker image on a Linux
x86-64 runner, under the same 512 MB cgroup limit the smallest hosting plan imposes. Exit code 137
means the kernel killed the process. The workflow is `.github/workflows/memory.yml` and can be run on
demand.

Peak resident set size is what a memory limit kills on, so peak is what is reported.

## Under a 512 MB limit

| Configuration | Peak RSS | Outcome | Headroom |
|---|---|---|---|
| bge-small embedder, chunk records, numpy vectors | 333 MiB | survives | 179 MB |
| the above plus the BM25 index | 469 MiB | survives | 43 MB |
| BM25 and dense in a Qdrant in-memory collection, no reranker | over 512 | **killed** | none |
| production: the above plus the cross-encoder | over 512 | **killed** | none |

## Without a limit, the production configuration

| Step | RSS | Peak |
|---|---|---|
| interpreter and imports | 138 MiB | 138 MiB |
| 11493 chunk records | 148 MiB | 148 MiB |
| bge-small embedder loaded | 329 MiB | 329 MiB |
| cross-encoder loaded | 389 MiB | 423 MiB |
| BM25 and Qdrant collection built | 591 MiB | 662 MiB |
| **one query** | 631 MiB | **662 MiB** |

The first run of this measurement put that last row at **2235 MiB**: one query cost 1.6 GB on top of
a 581 MiB steady state. The reranker was scoring 60 candidates in one batch of 64, because
`retrieval/rerank.py` passed no `batch_size` and fastembed pads every item in a batch to the longest
sequence in it. Giving it `batch_size=1` took the process peak from 2235 MiB to 662 MiB and the
query's own cost from 1654 MiB to 40 MiB, without changing a single result on any of the three
question sets.

That is what this file is for. The figures below are the fixed system.

## What each part costs, on Linux

Differences between the runs above:

| Part | Cost |
|---|---|
| bge-small embedder, loaded and warmed | 181 MiB |
| BM25 index, as `rank_bm25` builds it | 135 MiB |
| Qdrant in-memory collection of 11493 vectors | about 70 MiB, against 17 MiB for the same vectors in numpy |
| cross-encoder, loaded | 60 MiB resident, 94 MiB peak while loading |
| cross-encoder, scoring one query's 60 candidates | 40 MiB, against 1654 MiB before the batch size was bounded |
| chunk records | 11 MiB |

## What each part is worth

Measured with `eval.bootstrap`, paired question by question against the production runs in this
directory:

| Removed | Forum recall@5 | Dev recall@5 | Verdict |
|---|---|---|---|
| nothing (production) | 0.910 | 0.903 | |
| the cross-encoder | 0.920, +0.010 [-0.100, +0.120] | 0.879, -0.024 [-0.105, +0.065] | no measured effect |
| the cross-encoder and BM25 (dense only) | 0.770, **-0.140** [-0.270, -0.020] | 0.677, **-0.226** [-0.339, -0.121] | measured, both sets |

The cross-encoder costs 60 MiB at rest and 40 MiB per query, and buys nothing either question set
can see. It was the obvious thing to cut when a query cost 1.6 GB; now that it costs 40 MiB, the
case for cutting it rests on the 60 MiB and on the seconds it adds, which is a much weaker case.
BM25 costs 135 MiB and is worth 14 to 23 points of recall, so it is not going anywhere.

## What this decides

Nothing, now: there is no deployment, the app runs locally and the demo is a recording of it. The
numbers still answer a question worth having an answer to, which is what this system would need if
it were ever hosted, and they answer it differently than they did before the batch size was bounded.

A 512 MB instance is still out of reach, but no longer because of the query. The steady state is
591 MiB before a request arrives, and the Qdrant in-memory collection is 70 MiB of that against
17 MiB for the same vectors in numpy. Dropping Qdrant and bounding the `rank_bm25` index, which
holds the tokenised corpus and per-document term frequencies as Python objects, is what would close
the gap. Neither is measured, and neither is worth doing until something depends on it.

No generative model fits beside retrieval on that instance. Verified from file sizes on
2026-09-22: the smallest instruct model that exists in GGUF form is SmolLM2-135M at 88 MB of
weights, which needs a further 34 to 68 MiB of KV cache for a 3000-token prompt; every other
model's smallest quantisation is 172 MB or more, and Qwen2.5-0.5B, the smallest one commonly
reported to follow a structured output format, is 415 MB at its lowest quantisation. Next to
dense-only retrieval at 333 MiB, the 135M model fits at the edge and costs the 14 points above; next
to anything better, nothing fits.
