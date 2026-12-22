# Repository structure

This document maps the repository layout and the responsibility of every
package. It describes the completed design of the project; the current
implementation status of each component is recorded in
[`docs/ARCHITECTURE.md`](ARCHITECTURE.md) and [`docs/BONUSES.md`](BONUSES.md).

```mermaid
graph TD
    ROOT["repository root"] --> SRC["src/"]
    ROOT --> TESTS["tests/"]
    ROOT --> DATA["data/"]
    ROOT --> TOOLS["tools/"]
    ROOT --> DOCS["docs/"]
    ROOT --> CFG["Makefile · compose.yaml · pyproject.toml · uv.lock · Dockerfile"]
    ROOT --> ENTRY["README.md · USER.md · AGENTS.md"]
    SRC --> CORE["__main__.py · cli.py · config.py · models.py · pipeline.py · evaluation.py · api.py"]
    SRC --> SUB["chunking/ · indexing/ · retrieval/ · generation/ · utils/"]
```

## Top level

| Path | Role |
|---|---|
| `src/` | Complete implementation, invoked as `python -m src` via Python Fire. |
| `tests/` | Pytest suite, fixtures, coloured live runner (`run_tests.py`, `live_progress_plugin.py`). |
| `data/raw/vllm-0.10.1/` | Full upstream vLLM 0.10.1 corpus (2,874 files, 2,777 indexable), verbatim logical prefix. |
| `data/datasets/` | `AnsweredQuestions/` and `UnansweredQuestions/` public JSON datasets. |
| `data/processed/` | Generated index generation (`chunks.jsonl`, `bm25.json.gz`, `manifest.json`) plus bonus artifacts. |
| `data/output/` | Generated `search_results/` and `search_results_and_answer/` JSON. |
| `data/derived/` | Optional Markdown produced by PDF/HTML ingestion. |
| `tools/` | Upstream corpus archive, public datasets archive, moulinette zip. |
| `docs/` | Topic-scoped documentation and the authoritative subject `rag.md`. |
| `Makefile` | Container-only command surface; the host only needs `make` and `docker`. |
| `compose.yaml` | Optional Compose topology for the HTTP API and one-shot indexer. |
| `pyproject.toml`, `uv.lock` | Pinned dependencies; `uv sync` / `uv run` remain valid for the evaluator. |
| `Dockerfile` | CPU-only Python image with torch CPU wheel and cached `uv sync --frozen`. |

## Source packages

```mermaid
flowchart LR
    subgraph Core["Core orchestration"]
        MAIN["__main__.py\nFire + error boundary"] --> CLI["cli.py\nRagCLI"]
        CLI --> PIPE["pipeline.py\nSearch / Evaluate / Answer"]
        PIPE --> EVAL["evaluation.py\nIoU + recall@k"]
        CLI --> API["api.py\nHTTP endpoints (bonus 5)"]
    end
    subgraph Packages["Domain packages"]
        CH["chunking/\nAST · Markdown · Text · PDF · HTML"]
        IDX["indexing/\nwalker · tokenizer · BM25 · store · indexer · inspection · semantic · incremental"]
        RET["retrieval/\nretriever · hybrid · cache · router"]
        GEN["generation/\ncontext · prompt · llm"]
        UT["utils/\nio · text · paths · logging_utils"]
    end
    CLI --> RET
    PIPE --> GEN
    RET --> IDX
    PIPE --> CH
    GEN --> UT
    IDX --> UT
    RET --> UT
```

### `src/` files

| File | Responsibility |
|---|---|
| `__main__.py` | Fire entry point; converts expected `OSError`/`ValueError` to `error: ...` with exit code 1. |
| `cli.py` | `RagCLI`: `index`, `stats`, `show_chunk`, `inspect_chunks`, `search`, `search_dataset`, `answer`, `answer_dataset`, `evaluate`, `ingest_pdf`, `ingest_html`, `serve` (and model-cache helper flow via Makefile). |
| `config.py` | `DEFAULT_CORPUS_DIR`, `DEFAULT_INDEX_DIR` and shared defaults. |
| `models.py` | Pydantic v2 contracts: `MinimalSource`, `UnansweredQuestion`, `AnsweredQuestion`, `RagDataset`, `MinimalSearchResults`, `MinimalAnswer`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`. |
| `pipeline.py` | `SearchPipeline`, `EvaluatePipeline`, `AnswerPipeline`: lazy shared resources, `tqdm`, per-question error isolation, atomic validated JSON. |
| `evaluation.py` | `span_iou`, `is_match` (`IoU >= 0.05`), `question_recall`, `evaluate_retrieval`, dataset loaders, formatted report. |
| `api.py` | Bonus 5 HTTP application signatures (`create_app`, `health`, `search_endpoint`, `answer_endpoint`, `serve`). |

### `src/chunking/`

| File | Responsibility |
|---|---|
| `base.py` | `Chunk`, `BaseChunker`, `MAX_CHUNK_SIZE = 2000`, `line_windows`, stable chunk ids, `search_text`. |
| `python_chunker.py` | AST-based segmentation with decorators, comment attachment and oversize splitting. |
| `markdown_chunker.py` | Heading/fence-aware segmentation with breadcrumbs, paragraphs, lists and tables. |
| `text_chunker.py` | Whole-file or paragraph-packing with overlapping line-window fallback. |
| `pdf_chunker.py` | Optional PDF → Markdown/text conversion (`pdfplumber` + `pypdf`, table modes). |
| `html_chunker.py` | Optional stdlib main-content extraction and HTML → Markdown. |

### `src/indexing/`

| File | Responsibility |
|---|---|
| `walker.py` | `CorpusFile`, `CorpusWalker`: deterministic order, 16-extension allowlist, ignored dirs, preserved logical prefix. |
| `tokenizer.py` | NFKC, code-aware identifier splitting, versions, paths, stopwords, query dedup, `config()` for fingerprint. |
| `lexical.py` | `BM25Index`: postings, `df`, `doc_lengths`, `avgdl`, IDF, scalar `score`, NumPy-vectorised `search` and JSON serialisation. |
| `corpus.py` | `prepare_corpus`: one deterministic parallel pass of chunking, tokenisation, counts and per-file hashes. |
| `constants.py`, `validation.py`, `hashing.py`, `artifacts.py`, `manifest.py`, `store.py` | Persistence split by responsibility: atomic generation swap, checksums, stable fingerprint, backup recovery, strict load validation. |
| `indexer.py` | `Indexer`, `IndexResult`: validates parameters, orchestrates `prepare_corpus` + `build_from_counts` + `IndexStore.save`. |
| `inspection.py` | Read-only summaries, chunk lookup and in-memory chunk/BM25 preview. |
| `semantic.py` | Bonus 1: `SemanticIndex` signatures for CPU embeddings. |
| `incremental.py` | Bonus 3: `IndexDelta`, `plan_incremental_update`, `apply_incremental_update` signatures. |

### `src/retrieval/`

| File | Responsibility |
|---|---|
| `retriever.py` | `Retriever`: lazy load, `from_loaded` injection, `k * 20` pool, metadata/identifier rerank, ±150 char padding, span/size guards, optional semantic cosine tie-break. |
| `hybrid.py` | Bonus 2: `reciprocal_rank_fusion` and `fuse_lexical_semantic` signatures. |
| `cache.py` | Bonus 4: `QueryCache` signatures (LRU + SQLite). |
| `router.py` | Optional docs/code routing helper. |

### `src/generation/` and `src/utils/`

| File | Responsibility |
|---|---|
| `generation/context.py` | `read_source_text`, `build_context`: exact half-open spans, numbered snippets, real-token or estimated budget, truncation flags. |
| `generation/prompt.py` | Grounded system/user templates, numbered context, Qwen3 non-thinking chat template. |
| `generation/llm.py` | `GenerationConfig`, `QwenGenerator`: lazy `Qwen/Qwen3-0.6B`, deterministic generation, controlled fallback. |
| `utils/io.py` | Tolerant UTF-8 reads, atomic text/binary writes, JSON/JSONL helpers. |
| `utils/text.py` | `line_starts`, `pos_to_char`, `clamp_span`, `sliding_windows`, `normalize_unicode`. |
| `utils/paths.py`, `utils/logging_utils.py` | Path policy and actionable error formatting. |

## Test layout

`tests/` mirrors the source packages: `test_bm25.py`, `test_store.py`,
`test_tokenizer.py`, `test_chunk.py`, `test_python_chunker.py`,
`test_markdown_chunker.py`, `test_text_chunker.py`, `test_walker.py`,
`test_corpus.py`, `test_indexer.py`, `test_inspect.py`, `test_cli.py`,
`test_retrieval.py`, `test_retrieval_rerank.py`, `test_dataset.py`,
`test_evaluation.py`, `test_context.py`, `test_prompt.py`, `test_answer.py`,
`test_edge_cases.py`, `test_models.py`, `test_config.py`, `test_io.py`,
`test_offsets.py`, `test_smoke.py`, `test_pdf_chunker.py`,
`test_html_chunker.py`, `test_cli_ingest.py`, plus the five bonus test modules
(`test_semantic.py`, `test_hybrid.py`, `test_incremental.py`, `test_cache.py`,
`test_api.py`).

## Generated artifacts

```mermaid
flowchart TB
    IDX["data/processed/"] --> C["chunks.jsonl\n26,948 chunks"]
    IDX --> B["bm25.json.gz\npostings (gzip level 1)"]
    IDX --> M["manifest.json\nfingerprint · checksums · stats"]
    IDX -. "bonus opt-in" .-> E["embeddings.npy + embeddings_ids.json"]
    IDX -. "bonus opt-in" .-> Q["query_cache.sqlite"]
    OUT["data/output/"] --> S["search_results/&lt;SCOPE&gt;/&lt;dataset&gt;.json"]
    OUT --> A["search_results_and_answer/&lt;SCOPE&gt;/&lt;dataset&gt;.json"]
```

Generated data (`data/processed`, `data/output`, `data/datasets`, `*.npy`,
`*.sqlite`, model weights and caches) is ignored by `.gitignore`; the corpus
under `data/raw/vllm-0.10.1/` and `tools/vllm-0.10.1/` is tracked so a clean
checkout reproduces the canonical fingerprint.
