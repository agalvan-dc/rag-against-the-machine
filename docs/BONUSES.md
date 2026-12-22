# Bonuses

There are five bonuses, each worth one point on a CPU-only machine. They are
graded only after the whole mandatory part validates, and a bonus counts only
when implemented and working — not merely described. All five are designed as
**opt-in layers behind flags**: the default lexical path never loads an
embedding model, never reads `embeddings.npy`, never opens the cache database
and never starts a server.

## Status at a glance

| # | Bonus | Module | Status |
|---|---|---|---|
| 1 | Semantic embeddings | `src/indexing/semantic.py` | **Not implemented — signature only** |
| 2 | Hybrid retrieval | `src/retrieval/hybrid.py` | **Not implemented — signature only** |
| 3 | Incremental indexing | `src/indexing/incremental.py` | **Not implemented — signature only** |
| 4 | Query and index caching | `src/retrieval/cache.py` | **Not implemented — signature only** |
| 5 | Local HTTP API | `src/api.py`, `src/cli.py:serve` | **Not implemented — signature only** |

The corresponding tests (`tests/test_semantic.py`, `test_hybrid.py`,
`test_incremental.py`, `test_cache.py`, `test_api.py`) currently contain planned
cases. Recommended implementation order: **1 → 2 → 4 → 3 → 5** (cache before
incremental, so incremental can be measured with a cold cache).

```mermaid
flowchart LR
    B1["B1 Embeddings<br/>embeddings.npy"] --> B2["B2 Hybrid<br/>RRF fusion"]
    B4["B4 Cache<br/>LRU + SQLite"] -. "clean-cache baselines" .-> B3["B3 Incremental<br/>changed files"]
    B2 --> B5["B5 HTTP API<br/>/health /search /answer"]
    B3 --> B5
    B4 --> B5
```

---

## Bonus 1 — Semantic embeddings

**Goal:** add a vector index built with a lightweight CPU model
(`sentence-transformers/all-MiniLM-L6-v2`) next to the lexical index.

**Designed contract** (`src/indexing/semantic.py`):

```python
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDINGS_FILE = "embeddings.npy"
EMBEDDING_IDS_FILE = "embeddings_ids.json"

class SemanticIndex:
    def __init__(self, model_name=..., *, batch_size=32, device="cpu") -> None: ...
    def encode_texts(self, texts: list[str]) -> Any: ...
    def build(self, chunks: list[Chunk]) -> "SemanticIndex": ...
    def save(self, index_dir: str | Path) -> tuple[Path, Path]: ...
    @classmethod
    def load(cls, index_dir: str | Path) -> "SemanticIndex": ...
    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]: ...
```

```mermaid
flowchart LR
    CH["chunks.jsonl"] --> ENC["SentenceTransformer<br/>all-MiniLM-L6-v2 · CPU · batched"]
    ENC --> NPY["embeddings.npy<br/>(one normalized row per chunk)"]
    ENC --> IDS["embeddings_ids.json<br/>(aligned chunk order)"]
    Q["query"] --> ENC
    NPY --> COS["cosine similarity"]
    COS --> TOP["top-k (chunk_id, score)"]
```

**Approach:** encode `chunk.search_text` or body with normalised embeddings in
batches; align rows strictly with stored chunk order; validate shape/count on
load; wire `index --semantic` and `search --semantic`; import
`sentence_transformers` lazily. A lexical-only build and query must remain byte
and score identical to today. Measured potential in the ablation: using
`0.3 * cosine` as a pool rerank signal lifts docs to 92.00% / code to 86.87%;
semantic-only drops to 72.00% / 51.52%, so semantic must assist, not replace,
BM25.

**Acceptance:** `--semantic` writes both artifacts, `load` rejects mismatched
counts, default mode never imports the model, `make lint`/`make test` green.

---

## Bonus 2 — Hybrid retrieval

**Goal:** combine lexical and semantic rankings into a single result list.

**Designed contract** (`src/retrieval/hybrid.py`):

```python
DEFAULT_RRF_K = 60

def reciprocal_rank_fusion(rankings, *, rrf_k=60, limit=None) -> list[tuple[int, float]]: ...
def fuse_lexical_semantic(lexical, semantic, *, rrf_k=60, limit=None) -> list[tuple[int, float]]: ...
```

```mermaid
flowchart TB
    Q["Question"] --> LEX["BM25 ranking (chunk_id, score)"]
    Q --> SEM["Semantic cosine ranking (chunk_id, score)"]
    LEX --> RRF["RRF: sum 1 / (k + rank)"]
    SEM --> RRF
    RRF --> OUT["fused top-k → MinimalSource"]
```

**Approach:** rank-based fusion avoids calibrating BM25 and cosine score scales;
`rrf_k = 60`; deterministic tie-break by chunk index; documents present in
only one ranking still appear. Wire `search --method hybrid` and
`search_dataset --method hybrid`; if embeddings are missing, fail with a clean
message and keep `--method lexical` working.

**Acceptance:** identical rankings stay identical, one-sided documents survive,
hybrid is opt-in and never affects default lexical results.

---

## Bonus 3 — Incremental indexing

**Goal:** when a file changes, re-index only that file instead of rebuilding
the whole index.

**Designed contract** (`src/indexing/incremental.py`):

```python
@dataclass(frozen=True, slots=True)
class IndexDelta:
    added: list[str]
    modified: list[str]
    deleted: list[str]
    unchanged: list[str]
    @property
    def has_changes(self) -> bool: ...

def plan_incremental_update(manifest: IndexManifest, corpus_dir: str | Path) -> IndexDelta: ...
def apply_incremental_update(*, manifest, corpus_dir, index_dir, max_chunk_size=2000) -> "IndexResult": ...
```

```mermaid
flowchart LR
    MF["manifest.json<br/>per-file SHA-256"] --> DIFF["plan_incremental_update"]
    COR["current corpus hashes"] --> DIFF
    DIFF --> DELTA["IndexDelta<br/>added · modified · deleted · unchanged"]
    DELTA --> REUSE["reuse unchanged chunks & postings"]
    DELTA --> REC["re-chunk / re-tokenize / re-score changed files"]
    REUSE --> NEW["atomic new generation"]
    REC --> NEW
```

**Approach:** compare current per-file hashes with the manifest's
`file_fingerprints`; recalculate only changed chunks, remove deleted ones,
rebuild postings from the reused + new term counts, and persist through the
same atomic `IndexStore` path so the fingerprint and checksums stay valid. Wire
`index --incremental`; a full rebuild must always be available and produce the
same final index. Measure with bonus 4's cache cleared.

**Acceptance:** unchanged corpus reuses the index; one-file add/modify/delete
updates only affected chunks; incremental and full rebuilds agree exactly.

---

## Bonus 4 — Caching

**Goal:** cache the index and query results to speed up cold start and repeated
queries.

**Designed contract** (`src/retrieval/cache.py`):

```python
CACHE_DB = "query_cache.sqlite"

class QueryCache:
    def __init__(self, index_dir, *, enabled=False, max_memory_items=128) -> None: ...
    def make_key(self, *, fingerprint, query, k, method) -> str: ...
    def get(self, key: str) -> list[MinimalSource] | None: ...
    def set(self, key: str, sources: list[MinimalSource]) -> None: ...
    def clear(self) -> None: ...
    def stats(self) -> dict[str, Any]: ...
```

```mermaid
flowchart LR
    Q["query + k + method"] --> KEY["key = fingerprint + query + k + method"]
    FP["manifest.fingerprint"] --> KEY
    KEY --> LRU{"in-memory LRU"}
    LRU -->|miss| SQL{"SQLite query_cache.sqlite"}
    SQL -->|miss| RET["Retriever → MinimalSource"]
    RET --> SAVE["set LRU + SQLite"]
    LRU -->|hit| OUT["same ranked sources"]
    SQL -->|hit| OUT
```

**Approach:** in-memory `OrderedDict` LRU plus SQLite under `index_dir`; keys
include the index fingerprint, normalised query, `k` and retrieval method so a
corpus rebuild invalidates old entries automatically. Wire `--cache`; caching
must never alter ranking, and a cold run works with no database present.
`IndexStore` already supplies in-memory index reuse (one load per batch); this
bonus adds cross-process query persistence.

**Acceptance:** repeated queries hit the cache with identical results, changing
the fingerprint invalidates entries, `--cache` is opt-in, no tracebacks.

---

## Bonus 5 — Local HTTP API

**Goal:** expose querying and answering over a small local HTTP API so the
system can be driven by something other than the CLI.

**Designed contract** (`src/api.py` + `RagCLI.serve`):

```python
def create_app(*, index_dir=DEFAULT_INDEX_DIR, model_name="Qwen/Qwen3-0.6B") -> Any: ...
def health() -> dict[str, object]: ...
def search_endpoint(query: str, k: int = 5) -> dict[str, object]: ...
def answer_endpoint(query: str, k: int = 5) -> dict[str, object]: ...
def serve(host="127.0.0.1", port=8000, *, index_dir=DEFAULT_INDEX_DIR) -> None: ...
```

```mermaid
flowchart LR
    CL["HTTP client"] --> API["FastAPI app (loopback by default)"]
    API --> H["GET /health<br/>ready + fingerprint"]
    API --> S["POST /search<br/>query + k → MinimalSearchResults"]
    API --> A["POST /answer<br/>query + k → MinimalAnswer"]
    S --> P["SearchPipeline"]
    A --> AP["AnswerPipeline"]
```

**Approach:** reuse the Pydantic models from `src/models.py`; import FastAPI and
uvicorn lazily so the mandatory CLI never needs them; initialise `Retriever`
and `QwenGenerator` once at app startup; return clear 4xx responses for empty
queries or invalid bodies, never tracebacks. `make serve` is canonical;
`compose.yaml` is an optional layer adding healthcheck, `restart:
unless-stopped`, CPU/RAM limits, read-only `data/processed` for the API and a
one-shot `indexer` under the `tools` profile.

**Acceptance:** `/health` reports the fingerprint, `/search` and `/answer`
return valid contracts, invalid input yields 4xx, default CLI unaffected.
