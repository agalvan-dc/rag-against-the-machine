# Architecture

This document defines the RAG pipeline as a completed system: every stage, its
inputs/outputs, the data contracts, and the status of each part (including the
five bonuses). For the repository file map see [`STRUCTURE.md`](STRUCTURE.md);
for the stage internals see `INDEXING.md`, `RETRIEVAL.md`, `GENERATION.md` and
`BONUSES.md`.

## 1. Pipeline at a glance

```mermaid
flowchart TB
    subgraph Offline["Offline: build once"]
        C["Corpus<br/>data/raw/vllm-0.10.1"] --> W["Indexer / CorpusWalker"]
        W --> CH["Chunkers<br/>Python · Markdown · Text"]
        CH --> TK["Tokenizer"]
        TK --> BM["BM25Index + file hashes"]
        BM --> ST["IndexStore<br/>atomic generation"]
    end
    subgraph Online["Online: per question / dataset"]
        Q["Question"] --> R["Retriever<br/>BM25 k*20 pool + rerank"]
        ST --> R
        R --> S["MinimalSource spans<br/>≤ 2000 chars"]
        S --> CT["Context builder<br/>token budget"]
        CT --> PR["Grounded prompt<br/>non-thinking Qwen3"]
        PR --> LM["Qwen/Qwen3-0.6B<br/>CPU"]
        LM --> AN["Grounded answer"]
    end
    subgraph Scoring["Local evaluation"]
        S --> EV["evaluate<br/>IoU ≥ 0.05 → recall@k"]
        GT["AnsweredQuestions"] --> EV
    end
```

## 2. Stages and components

| Stage | Module | Responsibility | Status |
|---|---|---|---|
| Configuration & entry | `src/__main__.py`, `src/cli.py`, `src/config.py` | Fire dispatch, error boundary, defaults | **Implemented** |
| Data contracts | `src/models.py` | Pydantic v2 request/response models | **Implemented** |
| Corpus walking | `src/indexing/walker.py` | Deterministic order, extension allowlist, verbatim logical prefix | **Implemented** |
| Chunking | `src/chunking/*` | Python AST, Markdown and Text segmentations; exact spans | **Implemented** |
| Tokenization | `src/indexing/tokenizer.py` | NFKC, code-aware identifiers, versions, paths, stopwords | **Implemented** |
| Lexical index | `src/indexing/lexical.py`, `corpus.py` | From-scratch BM25 postings, `df`/`avgdl`/IDF, NumPy query scoring | **Implemented** |
| Persistence | `src/indexing/{store,manifest,artifacts,hashing,validation,constants}.py` | Atomic generation swap, SHA-256 checksums, stable fingerprint | **Implemented** |
| Orchestration & inspection | `src/indexing/{indexer,inspection}.py` | `Indexer`, `stats`, `show_chunk`, in-memory preview | **Implemented** |
| Retrieval | `src/retrieval/retriever.py` | Top-k BM25, `k*20` pool, metadata rerank, ±150 evidence padding | **Implemented** |
| Augmentation | `src/generation/context.py` | Exact span re-read, numbered snippets, real-token budget | **Implemented** |
| Prompting | `src/generation/prompt.py` | Grounded templates, Qwen3 non-thinking template | **Implemented** |
| Generation | `src/generation/llm.py` | Lazy `Qwen/Qwen3-0.6B`, deterministic decode, controlled fallback | **Implemented** |
| Pipelines | `src/pipeline.py` | `SearchPipeline`, `EvaluatePipeline`, `AnswerPipeline` | **Implemented** |
| Local evaluation | `src/evaluation.py` | `span_iou`, `is_match`, macro recall@k | **Implemented** |
| Optional ingestion | `src/chunking/{pdf,html}_chunker.py`, `cli.py` | PDF/HTML → derived Markdown | **Implemented** |
| Bonus 1 — Semantic embeddings | `src/indexing/semantic.py` | CPU vector index beside the lexical index | **Signature only** |
| Bonus 2 — Hybrid retrieval | `src/retrieval/hybrid.py` | RRF fusion of lexical and semantic rankings | **Signature only** |
| Bonus 3 — Incremental indexing | `src/indexing/incremental.py` | Re-index changed files only | **Signature only** |
| Bonus 4 — Caching | `src/retrieval/cache.py` | Fingerprint-aware LRU + SQLite query cache | **Signature only** |
| Bonus 5 — Local HTTP API | `src/api.py`, `src/cli.py:serve`, `compose.yaml` | `/health`, `/search`, `/answer` over local HTTP | **Signature only** |

## 3. Data contracts

```mermaid
classDiagram
    class MinimalSource {
        +str file_path
        +int first_character_index
        +int last_character_index
    }
    class UnansweredQuestion {
        +str question_id
        +str question
    }
    class AnsweredQuestion {
        +str question_id
        +str question
        +list~MinimalSource~ retrieved_sources
    }
    class RagDataset {
        +list~AnsweredQuestion~ rag_questions
    }
    class MinimalSearchResults {
        +str question_id
        +str question
        +list~MinimalSource~ retrieved_sources
    }
    class StudentSearchResults {
        +list~MinimalSearchResults~ search_results
        +int k
    }
    class MinimalAnswer {
        +str question_id
        +str question
        +list~MinimalSource~ retrieved_sources
        +str answer
    }
    class StudentSearchResultsAndAnswer {
        +list~MinimalAnswer~ search_results_and_answer
        +int k
    }
    RagDataset o-- AnsweredQuestion
    RagDataset o-- UnansweredQuestion
    AnsweredQuestion o-- MinimalSource
    StudentSearchResults o-- MinimalSearchResults
    MinimalSearchResults o-- MinimalSource
    StudentSearchResultsAndAnswer o-- MinimalAnswer
    MinimalAnswer o-- MinimalSource
```

**Invariants:** `file_path` keeps the exact `data/raw/vllm-0.10.1/` prefix;
`0 <= first < last <= len(file)`; `last - first <= 2000`; `question_id` is never
invented in batch mode; responses are validated via Pydantic before being
written atomically.

## 4. Runtime sequence

```mermaid
sequenceDiagram
    actor User
    participant CLI as RagCLI / RagCLI.serve
    participant Pipe as Pipelines
    participant Ret as Retriever
    participant Store as IndexStore
    participant Ctx as ContextBuilder
    participant LLM as QwenGenerator
    participant Eval as Evaluation

    User->>CLI: answer(query, k)
    CLI->>Pipe: dispatch
    Pipe->>Ret: search(query, k)
    Ret->>Store: load once (lazy, cached)
    Store-->>Ret: chunks + BM25 + manifest
    Ret-->>Pipe: k MinimalSource spans
    Pipe->>Ctx: read spans + token budget
    Ctx-->>Pipe: numbered snippets
    Pipe->>LLM: answer(query, sources)
    LLM-->>Pipe: grounded text or fallback
    Pipe-->>User: MinimalAnswer
    Note over Eval: evaluate(student.json, answered.json)<br/>uses only saved spans and GT
```

## 5. Command surface

All commands are container-only through `Makefile` (`APP = uv run --no-sync
--frozen python -m src`). Defaults are documented in [`USER.md`](../USER.md).

| Command | CLI invoked inside Docker |
|---|---|
| `make index` | `src index` |
| `make stats` | `src stats` |
| `make show-chunk` | `src show_chunk ...` |
| `make inspect-chunks` | `src inspect_chunks ...` |
| `make search` | `src search "$(Q)" --k $(K)` |
| `make search-dataset` | `src search_dataset --dataset_path ... --k ... --save_directory ...` |
| `make answer` | `src answer "$(Q)" --k $(K)` |
| `make answer-dataset` | `src answer_dataset --student_search_results_path ... --save_directory ...` |
| `make evaluate` | `src evaluate --student_search_results_path ... --dataset_path ... --k ...` |
| `make serve` | `src serve --host 0.0.0.0 --port 8000` (bonus 5 design) |
| `make ingest-pdf`, `make ingest-html` | `src ingest_pdf`, `src ingest_html` |

## 6. Bonus overview

```mermaid
flowchart LR
    LEX["Lexical BM25 (default)"] -->|opt-in| SEM["B1: embeddings.npy"]
    LEX --> HYB["B2: RRF fusion"]
    SEM --> HYB
    LEX --> INC["B3: changed-file delta"]
    LEX --> CACH["B4: LRU + SQLite cache"]
    LEX --> API["B5: /health · /search · /answer"]
```

All five bonuses are designed behind opt-in flags: the default path never loads
the embedding model, never reads `embeddings.npy`, never opens the cache
database, and never starts a server. Their detailed contracts, commands and
acceptance criteria are in [`BONUSES.md`](BONUSES.md).
