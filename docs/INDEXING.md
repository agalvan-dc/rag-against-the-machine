# Indexing

This document defines the completed indexing stage: corpus integrity,
chunking strategies, tokenization, BM25 construction and atomic persistence.
Implemented end to end; see [`ARCHITECTURE.md`](ARCHITECTURE.md) for status.

```mermaid
flowchart LR
    subgraph Input["Corpus"]
        C["data/raw/vllm-0.10.1/<br/>2,874 files · 2,777 indexable"]
    end
    subgraph Parallel["prepare_corpus (deterministic, parallel)"]
        W["CorpusWalker"] --> PICK["chunker_for_path"]
        PICK --> PY["PythonChunker (AST)"]
        PICK --> MD["MarkdownChunker"]
        PICK --> TX["TextChunker"]
        PY --> TK["Tokenizer + counts + SHA-256"]
        MD --> TK
        TX --> TK
    end
    subgraph Build["Build & persist"]
        TK --> BM["BM25Index.build_from_counts"]
        BM --> ST["IndexStore.save<br/>staging → atomic swap"]
        ST --> ART["chunks.jsonl · bm25.json.gz level 1"]
        ST --> MF["manifest.json<br/>fingerprint · checksums"]
    end
    C --> W
```

## 1. Corpus integrity gate

The upstream vLLM `v0.10.1` tree is tracked in both `tools/vllm-0.10.1/` and
`data/raw/vllm-0.10.1/`. The canonical facts are:

| Property | Value |
|---|---|
| Physical files | 2,874 |
| Indexable files (16 allowed extensions) | 2,777 |
| Chunks (`max_chunk_size = 2000`) | 26,948 |
| Vocabulary | 73,754 terms |
| Tokens | 3,764,617 |
| Build time in canonical Docker image | ~2.3 s (limit: 5 min) |
| Fingerprint | `b30d0f01e98ab61e9c08f41d50ee955a401b33b3f3050e00c68d31e6c30909a9` |

`.gitignore` anchors `/models/` so real corpus files under `docs/models/`,
`tests/models/` and `vllm/model_executor/models/` are never hidden. A clean
checkout that deviates from the fingerprint is an incomplete corpus, not a
retrieval bug.

## 2. Chunking strategies

`Chunk` validates `0 <= first < last <= len(text)` and
`length <= max_chunk_size <= 2000`, and computes a stable id plus
`search_text` (text + path + symbol + breadcrumb).

| Strategy | Selected for | Segmentation | Coverage notes |
|---|---|---|---|
| `PythonChunker` | `.py` | `ast` top-level nodes (classes, functions, decorators, imports, constants), oversize nodes split by lines | Attaches header, between-definition, inline and trailing comments; falls back to `line_windows` on `SyntaxError` |
| `MarkdownChunker` | `.md` | Headings outside fences/front matter, breadcrumbs, paragraphs, lists, tables | Packs complete sections without crossing heading boundaries |
| `TextChunker` | `.txt`, configs, headers, scripts | Whole file if short; otherwise complete paragraph runs, then overlapping line windows (120 chars) | Whitespace-only gaps are not indexed |

Optional ingestion converts external sources into derived Markdown without
altering the mandatory corpus:

- `make ingest-pdf INGEST_SOURCE=<pdf|dir> [TABLE_MODE=markdown|tsv|json|skip]`
  uses `pdfplumber` with `pypdf` fallback.
- `make ingest-html INGEST_SOURCE=<html|dir>` keeps `main`/`article`, headings,
  paragraphs, lists and code, and discards `nav`, `footer`, `script`, `style`,
  forms and ads.

Measured chunking improvement on the full corpus: 10.0 s → 2.4 s, coverage gaps
1,642 → 20 files (BOM/leading whitespace and trailing newline only).

## 3. Tokenizer

`Tokenizer` is shared by indexing and querying, so tokens always match:

- NFKC normalisation and Unicode support.
- Code-aware splitting: full identifiers plus parts
  (`trust_remote_code` → `trust`, `remote`, `code`), camelCase/snake_case/kebab,
  version numbers (`0.10.1`) and path segments.
- Natural stopwords are filtered without removing code-meaningful negatives
  (`not`, `no`, `only`, `all`, `any`) or short identifiers.
- Query-side deduplication; chunk-side metadata (`file_path`, `symbol`,
  `breadcrumb`) enters via `tokenize_chunk`.
- `TOKENIZER_VERSION` and `config()` feed the index fingerprint: a tokenizer
  change invalidates an old generation.

## 4. BM25 index

`BM25Index` implements the full ranking function in this repository (no
`rank_bm25`, no vector DB). Postings are pure Python `dict[str, list[(chunk_id,
tf)]]`; global `n_chunks`, `avgdl`, `df` and IDF are precomputed at build time.

```
idf(t)   = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(t,d) = idf(t) · tf(t,d) · (k1 + 1)
             / (tf(t,d) + k1 · (1 - b + b · dl(d) / avgdl))
```

Parameters: `k1 = 1.5`, `b = 0.5` (both configurable). `search(query_tokens, k)`
caches NumPy views per term, accumulates one float64 array, filters zero scores
and breaks ties deterministically by ascending chunk index. Measured speedup
over the original Python-dictionary scoring: **14.8x** (28.4 s → 1.9 s for 199
queries), with identical rankings and scores.

`build_from_counts` consumes the per-chunk counts produced in the parallel pass
and derives `df` from posting-list lengths, avoiding a second tokenisation.

## 5. Atomic persistence and validation

`IndexStore` writes one complete generation at a time:

```mermaid
stateDiagram-v2
    [*] --> Staging: write chunks.jsonl + bm25.json.gz
    Staging --> Manifest: write manifest.json last
    Manifest --> Swap: os.replace(staging, index_dir)
    Swap --> Active: keep .index.backup-* until success
    Staging --> Cleanup: failure before swap → remove staging
    Swap --> Restore: failure during swap → restore backup
    Active --> Loaded: load() validates checksums & fingerprint
    Restore --> Loaded
    Loaded --> [*]
```

| Artifact | Contents |
|---|---|
| `chunks.jsonl` | One row per chunk: `file_path`, `first`, `last`, `text`, `lang`, `symbol`, `breadcrumb`, `tf`. |
| `bm25.json.gz` | Canonical JSON postings, `doc_lengths`, `k1`, `b`, gzip level 1 (6.84 MB vs 20.27 MB plain). |
| `manifest.json` | `format_version`, `created_at`, `fingerprint`, counts, config, per-file hashes/sizes, artifact checksums, stats. |

The fingerprint is SHA-256 over canonical JSON of sorted per-file hashes plus
`format_version`, `chunker_version`, `max_chunk_size`, `k1`, `b` and tokenizer
config; `created_at` is excluded so identical inputs yield identical
fingerprints. `load()` validates JSON, version, sizes, SHA-256, fingerprint,
gzip, BM25 payload, chunk count and parameters; any failure raises a clean
`ValueError`/`FileNotFoundError` instructing a rebuild, never a traceback.

## 6. Inspection commands

```bash
make stats
make show-chunk CHUNK_ARGS="--chunk_id <id>"
make show-chunk CHUNK_ARGS="--path data/raw/vllm-0.10.1/vllm/entrypoints/llm.py --offset 0 --raw"
make inspect-chunks CHUNK_ARGS="--path data/raw/vllm-0.10.1/docs --max_files 5 --query 'openai server' --k 5"
```

`stats` reports manifest metadata, `manifest.n_files` (so fingerprinted files
with zero chunks are not under-counted), chunk lengths, languages, BM25
parameters and top terms. `inspect_chunks` builds an in-memory preview and
never writes to `data/processed`.
