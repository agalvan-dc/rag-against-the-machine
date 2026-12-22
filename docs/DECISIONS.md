# Design decisions and challenges

This document records the architectural choices, the trade-offs behind them and
the incidents that shaped the project. It describes the finished system and the
reasoning that led to it.

```mermaid
flowchart TB
    C1["Exact character spans<br/>not documents"] --> INV["One offset model<br/>across all stages"]
    C2["BM25 default<br/>lexical first"] --> OPT["Opt-in semantic / hybrid / cache"]
    C3["Atomic generations<br/>SHA-256 + fingerprint"] --> SAFE["Fail clean, never traceback"]
    C4["Container-only Makefile"] --> REP["Reproducible CPU image"]
    C5["General signals only"] --> NO["No question_id / path / answer hardcoding"]
    INV --> GATE["Canonical index gate:<br/>2,777 files · 26,948 chunks"]
    OPT --> GATE
    SAFE --> GATE
    REP --> GATE
    NO --> GATE
```

## 1. Decisions

### D1 — Spans, not documents

Every retrieved item is a `MinimalSource(file_path, first_character_index,
last_character_index)` — a half-open character range inside the verbatim
`data/raw/vllm-0.10.1/` tree, capped at 2000 characters. Chunking, retrieval,
context packing and evaluation all share this one offset model, so `IoU` is
computed over exact character sets and no downstream stage ever invents a path
or an offset. The trade-off is that evaluation becomes binary per question (one
ground-truth span, hard `IoU >= 0.05`), which forced the retrieval stage to
compete on *offsets*, not just files.

### D2 — BM25 from scratch, lexical first

`BM25Index` is implemented from first principles (postings, `df`, `avgdl`, IDF,
NumPy query scoring) rather than importing `rank_bm25` or a vector database.
The default path is purely lexical: `k1 = 1.5`, `b = 0.5`, a `k * 20` candidate
pool, a general evidence rerank and ±150 character padding. Semantic and hybrid
retrieval are opt-in bonuses that never alter default rankings or import the
embedding model unless requested. `b = 0.5` beat `b = 0.75` on code recall in
general ablations without degrading docs.

### D3 — Atomic generations with a fingerprint

`IndexStore` writes a complete generation to staging, writes `manifest.json`
last, then swaps the staging directory into `data/processed` with a backup for
rollback. Every artifact has a SHA-256 checksum; the fingerprint hashes sorted
per-file hashes plus `format_version`, `chunker_version`, `max_chunk_size`,
`k1`, `b` and tokenizer config — excluding `created_at` so identical inputs
yield identical fingerprints. `load()` re-verifies everything and raises a clean
`ValueError`/`FileNotFoundError` with a rebuild hint instead of crashing mid
query. The trade-off is a full-generation write on every rebuild, which is
acceptable at ~2.3 s; bonus 3 introduces the changed-file delta on top.

### D4 — Container-only ergonomics

Every `Makefile` target runs inside `rag-against-the-machine:latest` via
`uv run --no-sync --frozen`; the host only needs `make` and `docker`.
`pyproject.toml` and `uv.lock` remain the source of truth for the evaluator's
direct `uv sync` / `uv run python -m src`. This eliminates host Python drift
while keeping one dependency graph and one CPU-only torch wheel. `compose.yaml`
is an optional declarative layer over the same image, not a second build path.

### D5 — No shortcuts

No module reads `AnsweredQuestions`, no `question_id` or file path is hardcoded
for scoring, and no `src/` file imports the moulinette. Both `evaluate` and the
official grader compare predicted spans with `IoU >= 0.05` and verbatim
`file_path`; the local evaluator exists so the project can be tuned honestly
without touching the grading harness.

### D6 — Persistence split by responsibility

`store.py` was originally over 1,000 lines mixing serialisation, hashing,
manifests and validation. Splitting it into `hashing.py`, `manifest.py`,
`artifacts.py`, `validation.py`, `constants.py` and `store.py` kept every module
below 500 lines, made checksum logic unit-testable in isolation and preserved
the on-disk format and fingerprints byte for byte.

### D7 — Grounded generation with a controlled fallback

The Qwen3-0.6B model is loaded lazily and run deterministically on CPU inside
`torch.inference_mode()`. Context is packed by exact tokenizer token ids when a
tokenizer is available and by a deterministic char estimate otherwise. Any
load/generation failure or empty output returns an evidence-based fallback
string rather than a traceback — important for batch answering where one bad
question must not abort 100 others.

## 2. Challenges faced

```mermaid
flowchart LR
    INC["Incident / friction"] --> DIAG["Root cause"] --> FIX["General fix"]
    I1["Silent 32-target miss"] --> F1["Unanchored models/ in .gitignore hid 282 files"] --> S1["Restore v0.10.1 + anchor /models/ + fingerprint gate"]
    I2["Binary 'perfect or miss' recall"] --> F2["One GT span + IoU >= 0.05 threshold"] --> S2["Metadata rerank + ±150 padding + k*20 pool"]
    I3["Slow indexing and queries"] --> F3["Re-tokenisation, gzip 6, Python scoring dicts"] --> S3["Fused parallel pass + gzip 1 + NumPy scoring"]
    I4["Empty / huge contexts"] --> F4["Char estimates and unpruned spans"] --> S4["Token-budget packing + exact truncation + fallback"]
```

### C1 — A silently truncated corpus

`.gitignore` contained an unanchored `models/` pattern, which hid 282 genuine
vLLM files under `docs/models/`, `tests/models/` and
`vllm/model_executor/models/` from Git. A fresh checkout therefore indexed
2,495 files instead of 2,777, and 32 ground-truth sources pointed at missing
files (local recall 86.00% docs / 62.63% code). Restoring the files from upstream
`v0.10.1`, anchoring the ignore rule as `/models/` and adopting the canonical
fingerprint as the index gate recovered 9 docs and 23 code targets and lifted
results to 90.00% / 85.86%.

### C2 — "Perfect or miss" recall

Because each question has one ground-truth source and `is_match` is a hard
`IoU >= 0.05` threshold, `question_recall` is binary even though ranking quality
is continuous. Median best IoU on hits is 0.807 (docs) / 0.588 (code) versus
0.000 on misses. The response was to improve the *general* signal: tokenize
code identifiers and paths, score metadata/path/symbol matches in the rerank,
expand the winning chunk by ±150 characters and keep a `k*20` pool. Zero
overfits or per-question rules were used.

### C3 — CPU time budgets

Indexing originally took 96–104 s and 199 BM25 queries took 28.4 s. Fusing
chunking/tokenisation/counting/hashing into one deterministic parallel pass,
building postings from counts, changing gzip from level 6 to 1 (6.84 MB vs
5.77 MB, but 1.12 s vs 3.86 s on a write-once/read-many artifact) and
vectorising BM25 scoring with NumPy brought those to ~2.3 s and 1.9 s
respectively. Identical rankings and scores were preserved throughout.

### C4 — Graceful degradation

Malformed JSON, missing index, empty queries, missing model weights and empty
generations used to risk tracebacks in batch runs. Every boundary now validates
inputs, catches expected failures and emits either `error: <actionable message>`
(exit code 1) or a controlled fallback answer, while skipping only the failing
question in a batch.

## 3. Trade-offs carried into future work

- **Full-generation atomicity vs incremental speed:** today's index is always a
  consistent generation; bonus 3 must preserve that guarantee with changed-file
  deltas.
- **Pure lexical default vs semantic lift:** the semantic ablation shows +2 pp
  docs / +1 pp code when used as a pool bonus, but semantic-only collapses to
  72.00% / 51.52%; hybrid fusion stays opt-in.
- **Fixed ±150 padding:** good general recall, but a learned or file-type-aware
  window could help; no such tuning is needed to clear the mandatory gates.
- **Optional HTTP API:** loopback by default with lazy FastAPI/uvicorn imports
  keeps the mandatory CLI lean and safe.
