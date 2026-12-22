*This project has been created as part of the 42 curriculum by agalvan-.*

# RAG against the machine

> Ask a question about vLLM 0.10.1. Get the exact lines that answer it, then a
> grounded answer from a small CPU model. No fine-tuning, no vector database,
> no black-box ranker — just spans, BM25 and discipline.

```mermaid
flowchart LR
    C["vLLM 0.10.1<br/>2,874 files"] --> I["Chunk + tokenize<br/>BM25 inverted index"]
    I --> R["Top-k spans<br/>≤ 2000 chars"]
    Q["Question"] --> R
    R --> G["Qwen3-0.6B<br/>grounded answer"]
    R --> E["IoU ≥ 0.05<br/>recall@k"]
```

**Status:** the mandatory pipeline is implemented end to end (indexing, lexical
retrieval, grounded generation, local evaluation, Docker-only Makefile) and
validated at **90.00% docs / 85.86% code recall@5** on the public datasets.
The five bonuses are designed with opt-in signatures; see
[`docs/BONUSES.md`](docs/BONUSES.md) for their exact status.

---

## Description

The corpus is the full vLLM 0.10.1 source tree. Every question must be answered
by pointing to exact character ranges in those files and by generating a reply
grounded *only* in those ranges. The system is split into five explicit stages:
**indexing → retrieval → augmentation → generation → evaluation**.

The contract is deliberately tight: a source is a
`(file_path, first_character_index, last_character_index)` triple, `file_path`
keeps the verbatim `data/raw/vllm-0.10.1/` prefix, ranges are half-open, and no
emitted span exceeds `max_context_length = 2000` characters.

## Instructions

The host only needs `make` and `docker`. Every target runs inside the
CPU-only image `rag-against-the-machine:latest`; `pyproject.toml` and
`uv.lock` remain valid for the evaluator's direct `uv sync`.

```bash
make install       # build the image and sync dependencies with uv --frozen
make setup-data    # populate data/raw/vllm-0.10.1 and data/datasets
make index         # build data/processed in ~2 s
make lint          # flake8 + mypy with the mandatory flags
make test          # full pytest suite in Docker
```

Defaults: `Q="How does tensor parallelism work in vLLM?"`, `K=5`,
`MAX_CHUNK_SIZE=2000`, `SCOPE=UnansweredQuestions`. See
[`USER.md`](USER.md) for the full command catalogue and examples.

## System architecture

```mermaid
flowchart TB
    subgraph Data["Corpus & datasets"]
        RAW["data/raw/vllm-0.10.1"]
        DS["data/datasets"]
    end
    subgraph Index["Indexing (src/indexing, src/chunking)"]
        WALK["CorpusWalker"] --> CH["Python / Markdown / Text chunkers"]
        CH --> TOK["code-aware Tokenizer"]
        TOK --> BM["BM25Index + per-file hashes"]
        BM --> STORE["IndexStore: chunks.jsonl<br/>bm25.json.gz + manifest.json"]
    end
    subgraph Serve["Query path (src/retrieval, src/generation, src/pipeline)"]
        RETR["Retriever: BM25 pool + rerank + ±150 padding"] --> CTX["build_context: token-budgeted spans"]
        CTX --> PR["Grounded prompt (non-thinking Qwen3)"]
        PR --> LLM["Qwen/Qwen3-0.6B on CPU"]
    end
    subgraph Check["Evaluation (src/evaluation)"]
        EVAL["IoU ≥ 0.05 → recall@k"]
    end
    RAW --> WALK
    DS --> RETR
    STORE --> RETR
    LLM --> EVAL
```

Full component contracts: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Chunking strategy

Three deterministic strategies, selected by file type, all producing
`0 <= first < last <= len(text)` and `length <= 2000`:

- **Python** — AST boundaries (functions, classes, decorators, imports,
  constants), with header/between-definition/inline/trailing comments attached
  and oversize nodes split by lines.
- **Markdown** — headings outside fences and front matter, breadcrumbs,
  complete paragraphs, lists and tables packed into sections.
- **Text/config** — whole-file when short, otherwise complete paragraph runs
  before falling back to overlapping line windows.

Optional PDF and HTML ingesters convert external documents to derived Markdown
without touching the mandatory corpus. Details:
[`docs/INDEXING.md`](docs/INDEXING.md).

## Retrieval method

BM25 is implemented from scratch (pure-Python postings, NumPy-scored query):

```
idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(t, d) = idf(t) · tf · (k1 + 1) / (tf + k1 · (1 - b + b · dl / avgdl))
```

with `k1 = 1.5`, `b = 0.5`, and a query pool of `k * 20` candidates. A light
metadata rerank rewards query terms in path, basename, symbol, breadcrumb and
code identifiers; the winning chunk is expanded by up to ±150 characters
inside the same file (still ≤ 2000). This general, non-hardcoded recipe is what
lifts code recall from the raw-BM25 baseline of 74.75% to 85.86%. Local
evaluation matches by verbatim path and `IoU >= 0.05`. Details and the analysis
of the remaining 24 misses: [`docs/RETRIEVAL.md`](docs/RETRIEVAL.md).

## Performance analysis

| Metric | Measured | Mandatory limit |
|---|---:|---:|
| Index build (2,777 files / 26,948 chunks) | ~2.3 s | 5 min |
| 200 queries | ~4.7 s | 90 s |
| recall@5 — docs (100 q) | **90.00%** | 80% |
| recall@5 — code (99 q) | **85.86%** | 50% |
| `make lint` / `make test` | clean / 375 passed | clean / green |

The 10 + 14 misses are ranking/offset misses, not missing corpus files: the
ceiling with an oracle orderer on the same index is 98.00% docs / 98.99% code
at k=100, and one code ground-truth span (12 characters) is unmatchable under
`IoU >= 0.05`. Full numbers, ablations and charts:
[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

## Design decisions

1. **Spans, not documents.** Everything is a character range with an exact
   half-open contract; chunking, retrieval and context share one offset model.
2. **Lexical first.** BM25 is the default and the mandatory path; semantic and
   hybrid signals are opt-in and never change the default ranking.
3. **Atomic generations.** `IndexStore` writes a full generation to staging and
   swaps it in, with SHA-256 checksums and a corpus fingerprint; a bad manifest
   yields `error: ...`, never a traceback.
4. **Container-only ergonomics.** `make` is the single entry point; host Python
   is never used for the project workflow.
5. **No shortcuts.** No `question_id`, path or answer is hardcoded; no module in
   `src/` imports the moulinette.

Trade-offs and the incidents behind them (including the truncated corpus from
an unanchored `.gitignore`): [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Challenges faced

- **A silently truncated corpus.** `.gitignore` had `models/` unanchored and
  hid 282 real vLLM files; restoring them from upstream v0.10.1 and anchoring
  `/models/` recovered 9 docs and 23 code ground-truth targets.
- **"Perfect or miss" bimodality.** One ground-truth source per question plus a
  hard `IoU >= 0.05` threshold makes recall binary per question even though
  quality is continuous. The fix was general reranking and wider evidence
  windows, not per-question rules.
- **Speed under a CPU budget.** Fusing chunking/tokenisation/hashing in one
  parallel pass and vectorising BM25 scoring with NumPy brought indexing to
  ~2.3 s and 200 queries to ~4.7 s.

## Example usage

```bash
make search                 # default question, K=5 → ranked spans
make answer                 # default question, K=5 → grounded answer
make answer Q="How does prefix caching work in vLLM?" K=5
make search-dataset K=5 SCOPE=UnansweredQuestions
make evaluate GT=data/datasets/AnsweredQuestions/dataset_docs_public.json K=5
make compose-up             # optional local HTTP API on 127.0.0.1:8000
```

## Bonus status

| # | Bonus | Status |
|---|---|---|
| 1 | Semantic embeddings (`all-MiniLM-L6-v2`) | Designed, signature only |
| 2 | Hybrid retrieval (RRF fusion) | Designed, signature only |
| 3 | Incremental indexing | Designed, signature only |
| 4 | Query & index caching | Designed, signature only |
| 5 | Local HTTP API | Designed, signature only |

See [`docs/BONUSES.md`](docs/BONUSES.md) for the design, opt-in flags and
acceptance criteria of each one.

## Documentation map

| Document | What it defines |
|---|---|
| [`USER.md`](USER.md) | Day-to-day usage, commands, defaults, troubleshooting |
| [`docs/STRUCTURE.md`](docs/STRUCTURE.md) | Repository layout and module responsibilities |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Pipeline components, contracts and status |
| [`docs/INDEXING.md`](docs/INDEXING.md) | Corpus, chunkers, tokenizer, BM25, persistence |
| [`docs/RETRIEVAL.md`](docs/RETRIEVAL.md) | Ranking, span invariants, recall and misses |
| [`docs/GENERATION.md`](docs/GENERATION.md) | Context packing, prompting, Qwen3-0.6B |
| [`docs/BONUSES.md`](docs/BONUSES.md) | All five bonuses: status and approach |
| [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) | Benchmarks, thresholds, ablations |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Design decisions and challenges |
| [`docs/AGENTS.md`](docs/AGENTS.md) | Bootstrap rules for AI sessions |
| [`docs/rag.md`](docs/rag.md) | Authoritative subject |

## Resources

- [vLLM documentation](https://docs.vllm.ai/en/v0.10.1/) and the
  [vLLM 0.10.1 source](https://github.com/vllm-project/vllm/tree/v0.10.1) —
  the indexed corpus.
- [Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*](https://doi.org/10.1561/1500000019) — the ranking function.
- [Hugging Face: Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) —
  the CPU generation model; [sentence-transformers](https://www.sbert.net/) —
  reference for the semantic bonus.
- [Pydantic](https://docs.pydantic.dev/), [Fire](https://github.com/google/python-fire),
  [uv](https://docs.astral.sh/uv/) — data contracts, CLI and dependency locking.

**AI usage:** AI assistants were used for documentation drafting, test design,
code review, performance ablation analysis and debugging (including the corpus
integrity audit). All algorithms, indexing structures, retrieval scoring,
pipelines and tests were implemented and verified in this repository; final
decisions and validation were made by the author.
