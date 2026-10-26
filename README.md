*This project has been created as part of the 42 curriculum by agalvan-.*

# RAG against the machine

A Retrieval-Augmented Generation (RAG) system that indexes the
[vLLM](https://github.com/vllm-project/vllm) 0.10.1 source tree, retrieves the
exact passages that answer a question, and generates a grounded answer with
`Qwen/Qwen3-0.6B` on CPU only.

> **Status:** scaffolding and design are complete; the implementation is in
> progress. Sections marked with `TODO` are filled in as the corresponding
> milestone in [`PLANNING.md`](PLANNING.md) is validated.

---

## Description

The goal is to answer questions about a large, heterogeneous codebase without
fine-tuning anything. The system has to:

1. **Index** the corpus (Python sources, Markdown docs, text/config files) into
   small, self-contained chunks with exact character offsets.
2. **Retrieve** the top-k chunks for a question using a lexical ranker (BM25
   over an inverted index), implemented from scratch.
3. **Augment** the question with the raw text of the retrieved spans.
4. **Generate** an answer with Qwen3-0.6B, restricted to the retrieved context.
5. **Evaluate** retrieval quality with recall@k against a ground-truth dataset.

Every retrieved source is a `(file_path, first_character_index,
last_character_index)` triple whose span is at most 2000 characters, and whose
length is always `last - first`.

### Highlights

- **Lexical-first.** BM25 is the default and the mandatory path. Semantic
  retrieval and hybrid fusion are opt-in flags.
- **Code-aware chunking.** A Python AST chunker and a Markdown heading/fence
  chunker produce different, complementary segmentations.
- **No black boxes.** The tokenizer, BM25 scorer and inverted index are plain
  Python; there is no `rank_bm25` or vector database dependency.
- **Reproducible.** Dependencies are pinned by `uv.lock`; the container builds
  with `--frozen`.
- **CPU only.** `torch` is installed from the PyTorch CPU index.

---

## System architecture

```
                       ┌──────────────────────────────┐
  data/raw/vllm-0.10.1 │  corpus (py, md, txt, ...)   │
                       └──────────────┬───────────────┘
                                      │
                            ┌─────────▼─────────┐
                            │   chunking/       │  Python AST + Markdown
                            │   (per file type) │  + sliding window fallback
                            └─────────┬─────────┘
                                      │ Chunk(text, file_path, span)
                            ┌─────────▼─────────┐
                            │   indexing/       │  tokenizer + BM25 postings
                            │   lexical + store │  optional embeddings
                            └─────────┬─────────┘
                                      │ data/processed/
        ┌─────────────────────────────┼─────────────────────────────┐
        │                             │                             │
┌───────▼────────┐          ┌─────────▼─────────┐         ┌─────────▼─────────┐
│ retrieval      │          │ generation        │         │ evaluation        │
│ BM25 / hybrid  │          │ Qwen3-0.6B        │         │ recall@k, IoU     │
│ top-k, fusion  │          │ grounded answer   │         │ local + moulinette│
└───────┬────────┘          └─────────┬─────────┘         └───────────────────┘
        │                             │
┌───────▼────────┐          ┌─────────▼─────────┐
│ CLI (Fire)     │          │ Bonus 5: FastAPI  │
│ index/search/  │          │ local HTTP API    │
│ answer/evaluate│          └───────────────────┘
└────────────────┘
```

### Modules

| Path | Responsibility |
| --- | --- |
| `src/models.py` | Pydantic contracts: `MinimalSource`, `UnansweredQuestion`, `AnsweredQuestion`, `RagDataset`, `MinimalSearchResults`, `MinimalAnswer`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`. |
| `src/chunking/` | `base.py` (offset helpers), `python_chunker.py` (AST), `markdown_chunker.py` (headings, fences, tables), `text_chunker.py` (sliding window). |
| `src/indexing/` | `tokenizer.py` (code-aware), `lexical.py` (BM25 + postings), `semantic.py` (bonus embeddings), `store.py` (atomic persistence), `indexer.py` (orchestration). |
| `src/retrieval/` | `retriever.py` (top-k, RRF fusion, neighbour expansion), `cache.py` (bonus query cache). |
| `src/generation/` | `context.py` (span reading, token budget), `llm.py` (Qwen3 loading and prompting). |
| `src/pipeline.py` | `search_dataset`, `answer_dataset` orchestration. |
| `src/evaluation.py` | Local recall@k with IoU matching. |
| `src/api.py` | Bonus: FastAPI application. |
| `src/cli.py` | Fire command surface and error handling. |

---

## Chunking strategy

Two independent strategies are required, and the indexer picks one per file:

- **Python (`*.py`)** — the file is parsed with `ast`. Functions, classes,
  methods and module-level blocks become chunks. Spans are computed from
  `lineno`/`end_lineno` plus UTF-8 byte columns converted to character columns,
  so a chunk is always a verbatim slice of the original file. Oversized nodes
  are split on statement boundaries; if parsing fails, the chunker falls back to
  line windows.
- **Markdown / text (`.md`, `.txt`, `.rst`, configs)** — split on ATX headings,
  then on blank lines, keeping fenced code blocks and tables intact. The heading
  breadcrumb is prepended to the *search text only*, never to the stored span.
- **Everything else** — a sliding window with overlap.

Chunks target **700–1400 characters**, with a hard cap of **2000** (the
evaluator's `max_context_length`). Character offsets are half-open
`[first, last)`, matching Python slicing.

---

## Retrieval method

1. The query is tokenized with the same code-aware tokenizer used at index time
   (identifier splitting on `_`/`.`/camelCase, stemming-free normalization,
   path and symbol tokens, stop-word removal for prose only).
2. BM25 (`k1 = 1.5`, `b = 0.75`) scores every chunk from an inverted index with
   precomputed document frequencies and lengths.
3. The top-k chunks are mapped back to `MinimalSource` objects. Neighbouring
   chunks from the same file can be merged when they are contiguous and the
   merged span stays under 2000 characters.
4. **Bonus 1/2 (opt-in):** `all-MiniLM-L6-v2` embeddings are scored by cosine
   similarity, and the lexical and semantic rankings are fused with Reciprocal
   Rank Fusion (`k = 60`).

The evaluator matches a retrieved source with the ground truth when the file
path is identical and the intersection-over-union of the two character ranges
is at least **0.05**.

---

## Performance analysis

> `TODO` after the first end-to-end run. Target budget from the subject:
> indexing ≤ 5 min, 200 queries ≤ 90 s, recall@5 ≥ 80% (docs) and ≥ 50% (code).

| Metric | Target | Measured |
| --- | --- | --- |
| Indexing time (2874 files) | ≤ 300 s | `TODO` |
| 200 queries (warm) | ≤ 90 s | `TODO` |
| Recall@5 — docs | ≥ 80% | `TODO` |
| Recall@5 — code | ≥ 50% | `TODO` |
| Max source length | ≤ 2000 chars | enforced by invariant |

---

## Design decisions

- **`transformers` + `torch` instead of an external LLM SDK.** Qwen3-0.6B loads
  locally, works offline after the first download, and keeps the dependency
  graph auditable.
- **Hand-written BM25.** A pure-Python inverted index gives full control over
  tokenization, field weighting, persistence and incremental updates; the
  corpus (~13k chunks) is small enough that this is fast.
- **Span-first chunks.** Every chunk stores its exact character range, so the
  generator always sees original text and the evaluator always receives valid
  offsets.
- **Lexical by default, bonuses opt-in.** The mandatory pipeline must stay under
  the time budget and must never depend on a model download.
- **Half-open offsets.** `text[first:last]` reconstructs the chunk exactly; the
  IoU threshold absorbs the negligible off-by-one risk.
- **Atomic index writes.** The index is written to a temporary directory and
  renamed, so an interrupted run never leaves a corrupt store.
- **`uv` everywhere.** Same tool on the host and in the container; `uv.lock`
  makes the evaluator's `uv sync` deterministic.

---

## Challenges faced

> `TODO` — filled in during implementation. Planned entries: UTF-8 byte columns
> from `ast`, chunks crossing the 2000-character limit, Qwen3 "thinking" mode,
> disk/RAM constraints on the campus machines, and recall tuning without
> overfitting the public datasets.

---

## Instructions

### Requirements

- Python ≥ 3.10 (3.12 recommended)
- [`uv`](https://docs.astral.sh/uv/)
- ~4 GB of free disk for the CPU wheels and the Qwen3 weights
- No GPU required

If the home partition is small, keep the environment and the model cache on a
bigger volume. `uv` honours `UV_PROJECT_ENVIRONMENT` and `HF_HOME`; the Makefile
forwards `HF_HOME` to every command:

```bash
export UV_PROJECT_ENVIRONMENT=/big/disk/rag-venv
export HF_HOME=/big/disk/rag-hf
make install
```

`HF_HOME` can also be passed per command:
`make answer Q="..." HF_HOME=/big/disk/rag-hf`.

### Install

```bash
uv sync --all-groups
make setup-data        # copies the corpus and datasets into data/
make model-warmup      # optional: pre-download Qwen3-0.6B and MiniLM
```

`make setup-data` builds the layout the evaluator expects:

```
data/raw/vllm-0.10.1/...
data/datasets/AnsweredQuestions/{dataset_docs_public.json,dataset_code_public.json}
data/datasets/UnansweredQuestions/{dataset_docs_public.json,dataset_code_public.json}
data/processed/       # index
data/output/          # results
```

### Build the index

```bash
make index                       # default max chunk size 2000
make index MAX_CHUNK_SIZE=1200
```

### Query

```bash
make search Q="How do I enable LoRA adapters?" K=5
make answer Q="How do I enable LoRA adapters?" K=5
```

### Dataset commands

```bash
make search-dataset \
  DATASET=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  K=10 SCOPE=UnansweredQuestions

make answer-dataset \
  SR=data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  SCOPE=UnansweredQuestions

make evaluate \
  SR=data/output/search_results/AnsweredQuestions/dataset_docs_public.json \
  GT=data/datasets/AnsweredQuestions/dataset_docs_public.json \
  K=5
```

### Mandatory Makefile rules

```bash
make install       # uv sync --all-groups
make run ARGS="search \"LoRA\" --k 5"
make debug ARGS="search \"LoRA\" --k 5"
make clean
make lint          # flake8 + mypy with the subject flags
make lint-strict   # mypy --strict
```

### Docker (optional)

```bash
make docker-build
make docker-run ARGS='search "LoRA" --k 5'
make docker-shell
make docker-lint
make docker-test
```

The image is CPU-only and does not bake in the corpus, the index or the model
weights; they are mounted at runtime through the Makefile targets. Cache
directories are shared with the host to avoid re-downloading the model.

---

## Bonus features

All bonuses are opt-in and off by default, so the mandatory behaviour is
unchanged.

| # | Bonus | Flag / target | Implementation |
| --- | --- | --- | --- |
| 1 | Semantic embeddings | `--semantic` | `sentence-transformers` + `all-MiniLM-L6-v2`, `embeddings.npy` next to the lexical index. |
| 2 | Hybrid retrieval | `search --method hybrid` | Reciprocal Rank Fusion of the lexical and semantic rankings (`k = 60`). |
| 3 | Incremental indexing | `index --incremental` | Per-file hashes in the manifest; only changed files are re-chunked and re-scored. |
| 4 | Caching | `--cache` | In-memory LRU plus a SQLite query cache; index manifest cached across runs. |
| 5 | Local HTTP API | `make serve` | FastAPI endpoints `/search`, `/answer`, `/health` on `127.0.0.1:8000`. |

```bash
make index INDEX_ARGS="--semantic"
make search Q="..." SEARCH_ARGS="--method hybrid"
make serve
curl -s localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "How does prefix caching work?", "k": 5}'
```

---

## Example usage

```console
$ make search Q="How can I serve a model with an OpenAI-compatible API?" K=3
[
  {
    "question_id": "...",
    "question": "How can I serve a model with an OpenAI-compatible API?",
    "retrieved_sources": [
      {
        "file_path": "data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md",
        "first_character_index": 0,
        "last_character_index": 1180
      }
    ]
  }
]
```

`search_dataset` writes one JSON file per dataset under
`data/output/search_results/<Scope>/`, and `answer_dataset` writes the same
structure plus generated answers under
`data/output/search_results_and_answer/<Scope>/`.

---

## Resources

### RAG and retrieval

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks* (NeurIPS 2020) — <https://arxiv.org/abs/2005.11401>
- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and
  Beyond* — <https://doi.org/10.1561/1500000019>
- Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and
  individual rank learning methods* (SIGIR 2009)
- Sentence Transformers documentation —
  <https://www.sbert.net/>
- FAISS / vector search background (not used, but useful context) —
  <https://github.com/facebookresearch/faiss/wiki>

### Models and libraries

- Qwen3-0.6B model card — <https://huggingface.co/Qwen/Qwen3-0.6B>
- `transformers` documentation — <https://huggingface.co/docs/transformers>
- PyTorch CPU wheels — <https://download.pytorch.org/whl/cpu>
- `uv` documentation — <https://docs.astral.sh/uv/>
- Python `ast` reference — <https://docs.python.org/3/library/ast.html>
- FastAPI — <https://fastapi.tiangolo.com/>
- Python Fire — <https://github.com/google/python-fire>

### The corpus

- vLLM 0.10.1 — <https://github.com/vllm-project/vllm/tree/v0.10.1>

### Use of AI

AI assistance was used for:

- **Design and planning.** Structuring the implementation plan
  ([`PLANNING.md`](PLANNING.md)) and the theory reference
  ([`THEORY.md`](THEORY.md)), including the choice of BM25, chunking
  parameters, IoU matching and the bonus roadmap.
- **Scaffolding.** Drafting `pyproject.toml`, `uv.lock`, `Dockerfile`,
  `Makefile`, lint configuration and the `src/` module skeleton.
- **Documentation.** Drafting this README and the comments/docstrings in the
  generated scaffolding.
- **Code review.** Reviewing edge cases around character offsets, UTF-8 byte
  columns and the 2000-character limit.

All AI-generated code is reviewed, tested and owned by the author; the design
decisions and the final implementation are the author's responsibility. The
ground-truth datasets are used only for evaluation, never at query time.

---

## Project documentation

| File | Contents |
| --- | --- |
| [`rag.md`](rag.md) | The 42 subject (authoritative requirements). |
| [`THEORY.md`](THEORY.md) | Full theory: RAG, BM25, chunking, embeddings, Qwen3, evaluation, bonuses. |
| [`PLANNING.md`](PLANNING.md) | Chapter-by-chapter plan, acceptance criteria and calendar. |
| [`PROJECT_STATE.json`](PROJECT_STATE.json) | Compact project state for resuming work. |

---

## License

MIT.
