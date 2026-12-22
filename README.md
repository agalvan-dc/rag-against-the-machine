*This project has been created as part of the 42 curriculum by agalvan-.*

# RAG against the machine

A Retrieval-Augmented Generation (RAG) system that indexes the
[vLLM](https://github.com/vllm-project/vllm) 0.10.1 source tree, retrieves the
exact passages that answer a question, and generates a grounded answer with
`Qwen/Qwen3-0.6B` on CPU only.

> **Status:** Phases 0–2 (environment, indexing, retrieval and local evaluation)
> are complete and verified in Docker: `make index` builds `data/processed/` in
> ~2.3 s, and `make stats` / `make show-chunk` inspect the persisted index. On
> the full vLLM 0.10.1 corpus, public recall@5 is **90.00% docs** and **85.86%
> code**, with 200 queries in ~4.7 s, `make lint` clean and `make test` 375/375.
> End-to-end answer generation with `Qwen/Qwen3-0.6B` and bonuses 1–5 are the
> next milestones. The detailed plan is in
> [`docs/PLANNING.md`](docs/PLANNING.md); the next concrete steps are in
> [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md).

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
- **No black boxes.** The tokenizer, BM25 scorer and inverted index are implemented in this repository; there is no `rank_bm25` or vector database dependency. Postings are plain Python and query scoring is vectorised with NumPy.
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
| `src/config.py` | Paths, defaults and validation shared by every command; no hard-coded corpus or dataset paths. |
| `src/chunking/` | `base.py` (Chunk model + offsets), `python_chunker.py` (AST), `markdown_chunker.py` (headings, fences, tables), `text_chunker.py` (sliding window fallback). |
| `src/indexing/` | `walker.py` (deterministic corpus walk), `tokenizer.py` (code-aware), `lexical.py` (BM25 + NumPy scoring), `semantic.py` (bonus embeddings), `incremental.py` (bonus 3), `store.py` (atomic persistence + swap), `manifest.py` (manifest + fingerprints), `artifacts.py` (chunk rows + gzip JSON), `validation.py`, `hashing.py`, `constants.py`, `indexer.py` (orchestration), `inspection.py` (`stats`/`show_chunk`). |
| `src/retrieval/` | `retriever.py` (top-k, neighbour expansion), `hybrid.py` (bonus RRF), `cache.py` (bonus query cache), `router.py` (optional docs/code routing). |
| `src/generation/` | `context.py` (span reading, token budget), `prompt.py` (templates), `llm.py` (Qwen3 loading and generation). |
| `src/utils/` | `io.py` (UTF-8 reads, atomic writes), `text.py` (offsets/windows), `paths.py` (path + extension policy), `logging_utils.py` (errors without tracebacks). |
| `src/pipeline.py` | `search_dataset`, `answer_dataset`, `evaluate` orchestration. |
| `src/evaluation.py` | Local recall@k with IoU matching. |
| `src/api.py` | Bonus: FastAPI application. |
| `src/cli.py` | Fire command surface and error handling. |
| `tests/` | Unit, integration and bonus tests; `tests/fixtures/` holds tiny synthetic inputs. |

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
   precomputed document frequencies and lengths. Posting lists are cached as
   NumPy arrays, so all chunks matching a query term are scored in one vector
   operation; the ranking is stable and ties keep ascending chunk order.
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

Target budget from the subject: indexing ≤ 5 min, 200 queries ≤ 90 s,
recall@5 ≥ 80% (docs) and ≥ 50% (code).

| Metric | Target | Measured |
| --- | --- | --- |
| Indexing time (2,777 fingerprinted files / 26,948 chunks) | ≤ 300 s | **2.3 s** warm in Docker, **~15–16 s** cold/breakdown |
| BM25 search (199 public questions) | — | **1.9 s total / 9.6 ms per query** |
| 200 queries (warm, full pipeline) | ≤ 90 s | **4.7 s** in container (~7.6 s including Docker startup) |
| Recall@5 — docs (100 public answered questions) | ≥ 80% | **90.00%** (10 misses, threshold +10 pp) |
| Recall@5 — code (99 public answered questions) | ≥ 50% | **85.86%** (14 misses, threshold +35.86 pp) |
| Max source length | ≤ 2000 chars | enforced by invariant |

Indexing breakdown on the local corpus: fused `prepare_corpus` (chunking +
tokenization + term counts + per-file hashes) 6.8–8.3 s, BM25
`build_from_counts` 1.85–1.90 s, and artifact save 6.2 s. The save overlaps
`chunks.jsonl` and `bm25.json.gz` in a forked writer. Before this round the
same pipeline took 96–104 s, dominated by 69–72 s of tokenization. The final
end-to-end run over the real corpus wrote 26,948 chunks from 2,777 files
(73,754 terms, 3,764,617 tokens) in **2.3 s** with a warm page cache; the
persisted artifacts are 30 MB (`chunks.jsonl`), 6.6 MB (`bm25.json.gz`) and
526 KB (`manifest.json`). The exact chunk count depends on the Python version
(26,944 on 3.10, 26,948 on 3.12) because `tokenize()` changed; the corpus
fingerprint is identical and the Docker image uses 3.12.

---

## Design decisions

- **`transformers` + `torch` instead of an external LLM SDK.** Qwen3-0.6B loads
  locally, works offline after the first download, and keeps the dependency
  graph auditable.
- **Hand-written BM25, NumPy scoring.** A pure-Python inverted index gives full
  control over tokenization, field weighting, persistence and incremental
  updates; NumPy turns each posting list into arrays so a query accumulates its
  scores in one vector operation. The corpus is small enough that this is fast,
  and the persisted format stays plain, inspectable JSON.
- **Span-first chunks.** Every chunk stores its exact character range, so the
  generator always sees original text and the evaluator always receives valid
  offsets.
- **Lexical by default, bonuses opt-in.** The mandatory pipeline must stay under
  the time budget and must never depend on a model download.
- **Half-open offsets.** `text[first:last]` reconstructs the chunk exactly; the
  IoU threshold absorbs the negligible off-by-one risk.
- **Atomic index writes.** The index is written to a temporary directory and
  renamed, so an interrupted run never leaves a corrupt store.
- **One pass over the corpus.** `prepare_corpus` reads, chunks, tokenizes,
  counts terms and hashes each file inside a deterministic process pool, and
  `BM25Index.build_from_counts` reuses those counts. This keeps full indexing
  near 15 s without changing tokens, spans, rankings or the on-disk format.
- **Gzip level 1, not level 6.** The BM25 artifact is written once and read
  many times, so trading ~1 MB of disk for ~2.7 s less per build keeps the
  indexing budget comfortable while remaining portable, inspectable JSON.
- **`uv` as the single dependency manager.** `pyproject.toml` and `uv.lock`
  drive both the container image and the evaluator's host `uv sync`, so the
  environment is reproducible in either place. The `Makefile` always invokes
  `uv` inside the image, never on the host.

---

## Challenges faced

- **UTF-8 byte columns vs. character offsets.** `ast` reports byte columns, so
  `pos_to_char` converts them before slicing; every chunk keeps exact
  half-open character spans over the UTF-8 `errors="replace"` text used by both
  indexing and generation.
- **Chunks exceeding the 2000-character limit.** Large functions, classes or
  paragraphs are split recursively with `line_windows`, and every emitted
  `MinimalSource` is re-validated against `max_chunk_size <= 2000`.
- **Metadata dominating BM25.** `Chunk.search_text` appends `file_path`,
  `symbol` and `breadcrumb` to the indexed text, so queries naming a file or
  class made every chunk of that file score almost identically. A bounded
  query-aware rerank (explicit basename/stem/symbol mentions and identifier
  matches in the body), a wider candidate pool (`k * 20`) and ~150 characters
  of evidence padding lifted docs from 87.00% to 90.00% and code from 74.75%
  to 85.86% recall@5, with a holdout split showing 86–90% on both halves.
- **Qwen3 "thinking" mode.** The prompt disables thinking so a 0.6B CPU model
  spends its token budget on the grounded answer instead of internal monologue.
- **Disk/RAM constraints on campus machines.** `torch` is pinned to the CPU
  wheel, embeddings stay opt-in, and the index is stored as gzip level 1 JSON.
- **PDF and HTML ingestion without touching the mandatory corpus.** PDFs are
  converted to derived Markdown (tables as Markdown, with TSV/JSON fallbacks),
  and HTML keeps only main content, dropping boilerplate. Both write normal
  `.md` files that the standard walker, chunkers and index consume verbatim.

---

## Instructions

### Requirements

- Docker Engine with BuildKit (24 or newer) and `make`
- ~5 GB of free disk for the CPU image plus the Hugging Face cache
- No host Python, `uv`, `flake8`, `mypy` or `pytest` installation is needed
- No GPU required

Every target in the `Makefile` runs inside the project image. The host only
runs `make` and `docker`. The official evaluator can still execute
`uv sync` and `uv run` directly from the repository root: `pyproject.toml`
and `uv.lock` remain the single source of truth and the image is built from
the same lockfile. Nothing in `src/` depends on Docker.

If the home partition is small, keep the model cache on a bigger volume:

```bash
make install HF_CACHE=/big/disk/rag-hf
make setup-data HF_CACHE=/big/disk/rag-hf
```

`HF_CACHE` defaults to `$HOME/.cache/huggingface` and is mounted at
`/cache/huggingface` inside the container, so weights are downloaded once.

### Install

```bash
make install           # builds the image and runs uv sync inside it
make setup-data        # copies the corpus and datasets into data/
make model-warmup      # optional: pre-download Qwen3-0.6B and MiniLM
```

The image is built with the host UID/GID, so the index, outputs and caches
created in the bind mount belong to you and not to root. With **rootless
Docker** the Makefile passes `0/0` instead: inside a rootless user namespace
container root already maps to your host user, and arbitrary host UIDs are not
mappable (chown would fail with `Invalid argument`). No manual configuration is
needed; `make install`, `make compose-up` and `make compose-index` detect it.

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

### Inspect the index

```bash
make stats
make show-chunk CHUNK_ARGS="--chunk_id chunk-9b8574382dbdaf76"
make show-chunk CHUNK_ARGS="--path data/raw/vllm-0.10.1/vllm/entrypoints/api_server.py --offset 0"
make show-chunk CHUNK_ARGS="--chunk_id chunk-9b8574382dbdaf76 --raw"
```

`stats` prints the manifest, file/chunk counts, chunk-length distribution,
languages, BM25 parameters and the most frequent terms. `show-chunk` resolves a
chunk by stable id or by exact logical path plus character offset; `--raw`
returns only the stored text. The same commands are available directly as
`python -m src index|stats|show_chunk ...`.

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

All of them run inside Docker:

```bash
make install       # builds the image; dependencies are synced with uv
make run ARGS="search \"LoRA\" --k 5"
make debug ARGS="search \"LoRA\" --k 5"
make clean
make lint          # flake8 + mypy with the subject flags
make lint-strict   # mypy --strict
```

### Container details

```bash
make docker-build       # build the image
make shell              # interactive bash inside the container
make stop               # stop the HTTP API container
make docker-clean       # remove container and image
make rebuild            # remove and rebuild the image
```

The image is CPU-only and does not bake in the corpus, the index or the model
weights; the repository is bind-mounted at `/app` and the Hugging Face/uv
caches are mounted at runtime. The corpus under `tools/` is therefore copied
by `make setup-data` exactly as the evaluator expects, without bloating the
image. `make serve` publishes port `8000` on `127.0.0.1` (override with
`PORT=...`; use `BIND=0.0.0.0` only when the API must be reachable from another
machine) and binds inside the container to `0.0.0.0` so the host can reach it.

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
| 5 | Local HTTP API | `make serve` / `make compose-up` | FastAPI endpoints `/search`, `/answer`, `/health` on `127.0.0.1:8000`. |

```bash
make index INDEX_ARGS="--semantic"
make search Q="..." SEARCH_ARGS="--method hybrid"
make serve
curl -s localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "How does prefix caching work?", "k": 5}'
```

### Docker Compose (optional, bonus 5)

`make serve` remains the canonical way to run the API. The optional
`compose.yaml` adds a declarative healthcheck, restart policy, resource limits
and a one-shot indexer service. It uses the same Dockerfile and image, so it
does not introduce a second build path.

```bash
make compose-up        # start the API in the background
make compose-logs      # follow its logs
make compose-down      # stop and remove it

make compose-index     # run the indexer through the one-shot service
make compose-config    # validate and print the resolved configuration
```

The API is published on `127.0.0.1:${PORT:-8000}` by default. The service
mounts `data/processed` read-only and keeps the Hugging Face and uv caches on
the host. If `src/api.py` or the `serve` command is not implemented yet, the
container exits with the same message as `make serve`.

For a scaling demo, run the API without a fixed host port and put a reverse
proxy in front of it, then use `docker compose up --scale api=2`. Remember that
BM25 is CPU-bound and every replica loads its own copy of the index and model,
so a single replica is usually faster on a laptop.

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
  ([`PLANNING.md`](docs/PLANNING.md)) and the theory reference
  ([`THEORY.md`](docs/THEORY.md)), including the choice of BM25, chunking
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
| [`docs/rag.md`](docs/rag.md) | The 42 subject (authoritative requirements). |
| [`docs/THEORY.md`](docs/THEORY.md) | Full theory: RAG, BM25, chunking, embeddings, Qwen3, evaluation, bonuses. |
| [`docs/PLANNING.md`](docs/PLANNING.md) | Chapter-by-chapter plan, acceptance criteria, calendar and the plain-language indexing guide. |
| [`docs/PROJECT_STATE.json`](docs/PROJECT_STATE.json) | Compact project state for resuming work. |
| [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md) | Current state and the exact next implementation steps. |
| [`docs/TUTORIAL_STEP8_9.md`](docs/TUTORIAL_STEP8_9.md) | Extended tutorial for the `Indexer` and the `index`/`stats`/`show_chunk` CLI commands: signatures, imports, return values and tests. |
| [`docs/AGENTS.md`](docs/AGENTS.md) | Bootstrap rules for AI-assisted sessions. |

---

## License

MIT.
