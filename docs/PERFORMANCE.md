# Performance analysis

All numbers below are measured on the full vLLM 0.10.1 corpus (2,874 files,
2,777 indexable, 26,948 chunks) inside the canonical CPU Docker image, with the
public `AnsweredQuestions` / `UnansweredQuestions` datasets and `k = 5` unless
stated otherwise.

## 1. Mandatory thresholds vs measured results

| Requirement | Limit | Measured | Margin |
|---|---:|---:|---:|
| Indexing time | ≤ 5 min | **~2.3 s** | ~130× |
| 200 queries | ≤ 90 s | **~4.7 s** | ~19× |
| recall@5 — docs | ≥ 80% | **90.00%** (10 misses / 100) | +10 pp |
| recall@5 — code | ≥ 50% | **85.86%** (14 misses / 99) | +35.86 pp |
| Max context length | 2000 chars | `<= 2000` enforced on every source | exact |
| `make lint` / `make test` | clean / green | clean (80 files) / **375 passed** | — |

```mermaid
xychart-beta
    title "Recall@5: baseline vs final"
    x-axis ["docs", "code"]
    y-axis "recall@5" 0% --> 100%
    line [87.00, 74.75]
    line [90.00, 85.86]
```

Before the evidence-aware rerank, raw BM25 scored 87.00% docs / 74.75% code;
before restoring the truncated corpus, local scores were 86.00% / 62.63% with
32 ground-truth targets pointing at missing files. The canonical fingerprint
`b30d0f01e98ab61e9c08f41d50ee955a401b33b3f3050e00c68d31e6c30909a9` is the
gate that guarantees the numbers are comparable.

## 2. Indexing breakdown

Fusing chunking, tokenisation, term counting and file hashing in one
deterministic parallel pass (`prepare_corpus`), building postings from counts
(`build_from_counts`), gzip level 1 and overlapping artifact writes reduced
indexing from **96–104 s to ~15–16 s** cold and **~2.3 s** with a warm page
cache:

| Stage | Before | Optimised |
|---|---:|---:|
| `prepare_corpus` | 90–99 s | 6.8–8.3 s |
| `build_from_counts` | 4.3–4.5 s | 1.85–1.90 s |
| Save artifacts | 16.9 s | 6.2 s |

Artifact sizes: `chunks.jsonl` 30 MB, `bm25.json.gz` 6.6 MB,
`manifest.json` 526 KB. Gzip compression benchmark on the 20.27 MB BM25
payload: level 1 → 6.84 MB / 1.12 s; level 6 → 5.77 MB / 3.86 s; level 9 →
5.72 MB / 20.46 s; pickle 5 → 17.19 MB / 0.32 s. Level 1 wins because the
index is written once and read many times.

## 3. Query scoring speed

`BM25Index.search` caches NumPy views of posting lists per term, accumulates
one float64 score array, and sorts with `np.lexsort` for stable tie-breaks:

| Implementation | 199 queries | Per query |
|---|---:|---:|
| Python dictionary updates | 28.4 s | 142.7 ms |
| NumPy accumulation | **1.9 s** | **9.6 ms** |

Speedup **14.8×**, identical rankings and scores.

## 4. Recall curve and ceiling

| k | 1 | 3 | 5 | 10 | 20 | 50 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Docs | 71.00 | 89.00 | **90.00** | 94.00 | 96.00 | 96.00 | 98.00 |
| Code | 55.56 | 75.76 | **85.86** | 90.91 | 95.96 | 96.97 | 98.99 |

At k=5, 18 of 24 misses already contain a valid chunk inside the `k*20 = 100`
pool; 5 fall outside the pool; 1 is structurally impossible (a 12-character
ground-truth span with best IoU ≈ 0.009 < 0.05). With an oracle orderer on the
same index, the ceiling is 98.00% docs / 98.99% code at k=100. See
[`RETRIEVAL.md`](RETRIEVAL.md) for the bimodality analysis.

## 5. General ablations (no hardcoded rules)

| Configuration | Docs recall@5 | Code recall@5 |
|---|---:|---:|
| Default (`k1=1.5, b=0.5`, pool 20, padding ±150, metadata rerank) | **90.00%** | **85.86%** |
| `b = 0.75` (previous default) | 90.00% | ~85.86% (baseline) |
| `b = 0.5` | 90.00% | **87.88%** |
| Hybrid `0.3 · cosine(all-MiniLM-L6-v2)` on the pool | **92.00%** | 86.87% |
| Semantic-only cosine | 72.00% | 51.52% |
| `max_per_file <= 3` / coverage-IDF / aggressive RRF | much worse | much worse |
| Larger pool (beyond `k*20`) | no gain | no gain |

All ablations are general signals validated on both splits; none reads
`AnsweredQuestions`, `question_id` or specific file paths from `src/`.

## 6. Reproducing the measurements

```bash
make index
make stats
make search-dataset DATASET=data/datasets/UnansweredQuestions/dataset_docs_public.json K=5 SCOPE=UnansweredQuestions
make evaluate SR=data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
       GT=data/datasets/AnsweredQuestions/dataset_docs_public.json K=5
make search-dataset DATASET=data/datasets/UnansweredQuestions/dataset_code_public.json K=5 SCOPE=UnansweredQuestions
make evaluate SR=data/output/search_results/UnansweredQuestions/dataset_code_public.json \
       GT=data/datasets/AnsweredQuestions/dataset_code_public.json K=5
make lint && make test
```

The official grade is produced by the provided moulinette during the defense;
`src/evaluation.py` reproduces its local equivalent (`IoU >= 0.05`, verbatim
`file_path`, macro recall@k).
