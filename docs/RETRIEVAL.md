# Retrieval and evaluation

This document defines the completed retrieval stage: candidate generation,
reranking, evidence windows, span invariants and recall@k measurement.

```mermaid
flowchart TB
    Q["Question"] --> TOK["tokenize_query"]
    TOK --> POOL["BM25 search<br/>pool = min(n_chunks, k × 20)"]
    POOL --> RR["_rerank_hits<br/>path · basename · stem · symbol · identifiers"]
    RR -. "optional semantic_weight > 0" .-> SEM["cosine bonus on pool"]
    RR --> SEL["_select_sources<br/>dedup + max_per_file"]
    SEM --> SEL
    SEL --> PAD["_padded_source<br/>±150 chars inside same file"]
    PAD --> OUT["≤ k MinimalSource spans ≤ 2000"]
```

## 1. Candidate generation

The `Retriever` loads the index generation lazily once per instance (a 200-question
batch pays decompression once) and supports `from_loaded` injection for tests.
Invalid `k`, empty queries and whitespace-only queries return `[]` or raise a
clean `ValueError` without touching disk.

For each question it tokenises with the shared `Tokenizer`, asks `BM25Index` for
`k * pool_multiplier` candidates (`pool_multiplier = 20`), and keeps a generous
pool so reranking and deduplication cannot starve the final `k` slots.

## 2. Evidence-aware reranking

BM25 is strong at selecting the right *file* but weak at choosing the right
*offset* inside a long file. The rerank adds bounded, general bonuses to
normalised lexical scores for query terms appearing in:

- `file_path`, basename and stem (module-name intent),
- `symbol` and `breadcrumb` (definitions and doc sections),
- `snake_case` / `CamelCase` / `UPPER_CASE` identifiers in the chunk body.

`semantic_weight` (default `0.0`) optionally adds a bounded cosine bonus from
an injected or lazily loaded CPU encoder over the same pool. At `0.0` the
default path never imports `sentence_transformers` or loads embeddings.

## 3. Evidence windows and invariants

A selected chunk is expanded by up to `_DEFAULT_CONTEXT_PADDING = 150`
characters on each side, clamped to the source file's bounds and to
`max_chunk_size <= 2000`, using a cached map of per-file character lengths.
Every emitted `MinimalSource` is deduplicated by `(file_path, first, last)` and
satisfies:

```
file_path == "data/raw/vllm-0.10.1/..."   (verbatim)
0 <= first_character_index < last_character_index <= len(file)
last_character_index - first_character_index <= 2000
```

## 4. Local evaluation

`src/evaluation.py` never imports the moulinette. It matches a predicted source
to a ground-truth source when `file_path` is verbatim-equal and:

```
IoU(a, b) = |a ∩ b| / |a ∪ b| >= 0.05
question_recall = hits / ground_truth_sources_for_question
recall@k = macro average over questions
```

Canonical results in Docker (`make search-dataset` + `make evaluate`, k=5,
`IoU >= 0.05`, full 2,777-file corpus):

| Dataset | Questions | recall@5 | Misses | Raw-BM25 baseline |
|---|---:|---:|---:|---:|
| Docs (`dataset_docs_public.json`) | 100 | **90.00%** | 10 | 87.00% |
| Code (`dataset_code_public.json`) | 99 | **85.86%** | 14 | 74.75% |

Mandatory thresholds: 80% docs / 50% code, both cleared with wide margin.
200 queries run in ~4.7 s inside the container (limit: 90 s).

## 5. Why "perfect or miss"

```mermaid
xychart-beta
    title "Recall@k curve on public datasets"
    x-axis ["k=1", "k=3", "k=5", "k=10", "k=20", "k=50", "k=100"]
    y-axis "recall" 0% --> 100%
    line [71.00, 89.00, 90.00, 94.00, 96.00, 96.00, 98.00]
    line [55.56, 75.76, 85.86, 90.91, 95.96, 96.97, 98.99]
```

Each question has **exactly one** ground-truth source, so `question_recall` is
binary (`0` or `1`), and `is_match` is a hard threshold. Median best IoU on
hits is 0.807 (docs) / 0.588 (code) versus 0.000 on misses: BM25 usually finds
the file (median rank of the first useful chunk = 1), but the top-5 slots are a
competition over *offsets* within that file (~2.41 docs and ~3.08 code chunks
per hit come from the same file).

Analysis of the 24 misses at k=5:

- 18/24 have a valid chunk inside the `k*20 = 100` BM25 pool but lose one of
  the 5 output slots to a competing chunk.
- 5/24 fall outside the BM25 pool.
- 1/24 is structurally impossible: ground-truth question
  `0d29b0e8-686c-41b7-9a48-50f8e4bc63de` has a 12-character span
  (`""" \n        `) whose best attainable IoU is ~0.009 < 0.05.

The oracle-ranking ceiling on the same index is **98.00% docs / 98.99% code at
k=100**. Zero misses without overfitting to public questions is not reachable;
all improvements therefore use general signals (see
[`PERFORMANCE.md`](PERFORMANCE.md) for measured ablations).
