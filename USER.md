# User guide

This guide is for running **RAG against the machine** day to day. The host only
needs `make` and `docker`; every command below executes inside the canonical
CPU image `rag-against-the-machine:latest`.

```mermaid
flowchart LR
    A["make install"] --> B["make setup-data"]
    B --> C["make index"]
    C --> D["make search / answer"]
    C --> E["make search-dataset"]
    E --> F["make evaluate"]
    E --> G["make answer-dataset"]
```

## 1. First run

```bash
make install       # build the image, uv sync --frozen inside it
make setup-data    # copy the full vLLM 0.10.1 corpus and 4 public JSON datasets
make index         # write data/processed/{chunks.jsonl,bm25.json.gz,manifest.json}
make stats         # inspect the resulting generation
```

`make index` is the integrity gate: on the complete corpus it builds **2,777
files / 26,948 chunks** with fingerprint
`b30d0f01e98ab61e9c08f41d50ee955a401b33b3f3050e00c68d31e6c30909a9` and takes
about **2.3 s**. If the fingerprint differs, the corpus is incomplete or the
configuration changed.

## 2. Defaults you can rely on

| Variable | Default | Used by |
|---|---|---|
| `K` | `5` | `search`, `answer`, `search-dataset`, `evaluate`, `answer-dataset` |
| `Q` | `How does tensor parallelism work in vLLM?` | `search`, `answer` |
| `MAX_CHUNK_SIZE` | `2000` | `index`, `inspect-chunks`, `compose-index` |
| `SCOPE` | `UnansweredQuestions` | `search-dataset`, `answer-dataset` |
| `DATASET` | `data/datasets/UnansweredQuestions/dataset_docs_public.json` | `search-dataset` |
| `SR` | `data/output/search_results/$(SCOPE)/dataset_docs_public.json` | `evaluate`, `answer-dataset` |
| `GT` | `data/datasets/AnsweredQuestions/dataset_docs_public.json` | `evaluate` |
| `BIND` / `PORT` | `127.0.0.1` / `8000` | `serve`, `compose-up` |
| `HF_CACHE` / `UV_CACHE` | `~/.cache/huggingface` / `~/.cache/uv` | all Docker runs |
| `V` | unset | set `V=1` to echo raw commands |

## 3. Single query and grounded answer

```bash
make search                                   # uses default Q and K
make answer                                   # uses default Q and K
make search Q="How does prefix caching work in vLLM?" K=5
make answer Q="How does prefix caching work in vLLM?" K=5
make search Q="tensor parallelism" K=3 SEARCH_ARGS="--json"
```

`search` prints ranked `path [first:last]` lines, or a `StudentSearchResults`
JSON with `--json`. `answer` loads `Qwen/Qwen3-0.6B` lazily, packs the retrieved
spans into a token-budgeted context and prints a grounded answer. If the model
cannot be loaded or produces nothing, it returns a controlled fallback built
from the retrieved evidence instead of a traceback.

Warm the model cache once before offline work:

```bash
make model-warmup                             # Qwen/Qwen3-0.6B + all-MiniLM-L6-v2
make model-list                               # curated presets
make model-search QUERY="Qwen3" LIMIT=5       # query the HF Hub
make rm                                       # clear HF cache and re-warm
```

## 4. Batch datasets and evaluation

```bash
make search-docs                              # public docs UnansweredQuestions
make search-code                              # public code UnansweredQuestions
make search-dataset DATASET=data/datasets/UnansweredQuestions/dataset_code_public.json K=5 SCOPE=UnansweredQuestions

make evaluate GT=data/datasets/AnsweredQuestions/dataset_docs_public.json K=5
make evaluate SR=data/output/search_results/UnansweredQuestions/dataset_code_public.json \
       GT=data/datasets/AnsweredQuestions/dataset_code_public.json K=5

make answer-dataset SR=data/output/search_results/UnansweredQuestions/dataset_docs_public.json
```

Results are written under `data/output/search_results/<SCOPE>/` and
`data/output/search_results_and_answer/<SCOPE>/`. `evaluate` computes local
macro recall@k with exact path matching and `IoU >= 0.05`; the official score is
produced by the moulinette during the defense (never imported by `src/`).

## 5. Inspection and optional ingestion

```bash
make show-chunk CHUNK_ARGS="--chunk_id <id>"
make show-chunk CHUNK_ARGS="--path data/raw/vllm-0.10.1/vllm/entrypoints/llm.py --offset 0 --raw"
make inspect-chunks CHUNK_ARGS="--path data/raw/vllm-0.10.1/docs --max_files 5 --query 'openai server' --k 5"
make ingest-pdf INGEST_SOURCE=<pdf|dir> TABLE_MODE=markdown
make ingest-html INGEST_SOURCE=<html|dir>
```

Ingestion writes derived Markdown under `data/derived` and never changes the
mandatory corpus.

## 6. Quality gates and development

```bash
make lint          # flake8 + mypy mandatory flags
make lint-strict   # flake8 + mypy --strict
make test          # full suite with live coloured progress
make test-fast     # skip slow cases
make test-index    # Phase 1 indexing tests
make test-bonus    # bonus-marked tests
make coverage      # pytest --cov=src
make shell         # interactive bash inside the image
make run ARGS='search "LoRA" --k 5'   # generic CLI invocation
make debug ARGS='search "LoRA" --k 5' # CLI under pdb
make clean         # remove caches inside the container
make fclean        # clean + remove index/outputs/image
```

## 7. Optional local HTTP API (bonus 5 design)

```bash
make serve         # canonical Docker run on 127.0.0.1:8000
make stop          # stop the container named by CONTAINER

make compose-up    # background Compose API on BIND:PORT with healthcheck
make compose-logs
make compose-down
make compose-index # one-shot indexer service (profile tools)
make compose-config
```

Compose is an optional layer over the same image; it never replaces `make`.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `error: ... index missing or invalid` | Run `make index` first; `make stats` validates checksums and fingerprint. |
| `make test` skips `test_retrieval_rerank` | `data/processed` is absent; run `make index`. |
| Fingerprint is not `b30d0f01...09a9` | Corpus or BM25 config differs; check `make setup-data` and `.gitignore` (`/models/` must stay anchored). |
| `make answer` returns the fallback text | Model weights not cached or CPU generation failed; run `make model-warmup` and retry. |
| `make lint-stricy` | Typo; the target is `make lint-strict`. |
| Permission errors on bind mounts | Docker rootless is auto-detected; rebuild with `make install`. |

For the architecture behind these commands, start with
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); for the complete command and
module map, see [`docs/STRUCTURE.md`](docs/STRUCTURE.md).
