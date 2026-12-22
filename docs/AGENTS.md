# Agent bootstrap

Short, stable orientation for AI sessions working on this repository. The
human-facing documentation lives in the other files in `docs/`; the live
machine-readable snapshot of the current worktree is `.agent-state.json` at
the repository root (git-ignored).

```mermaid
flowchart LR
    STATE[".agent-state.json<br/>current reality"] --> ARCH["ARCHITECTURE.md<br/>contracts + status"]
    ARCH --> STRUCT["STRUCTURE.md<br/>file map"]
    STRUCT --> TOPIC["Topic docs<br/>INDEXING · RETRIEVAL · GENERATION<br/>BONUSES · PERFORMANCE · DECISIONS"]
    TOPIC --> SUBJECT["rag.md<br/>literal requirements"]
    STATE -. "when done" .-> STATE
```

## Read order

1. `.agent-state.json` — current status, metrics, pending work.
2. `docs/ARCHITECTURE.md` — component contracts and status of every part.
3. `docs/STRUCTURE.md` — file map before editing any module.
4. The topic document for the change (`INDEXING.md`, `RETRIEVAL.md`,
   `GENERATION.md`, `BONUSES.md`, `PERFORMANCE.md`, `DECISIONS.md`).
5. `docs/rag.md` — only to verify a literal requirement of the subject.
6. `USER.md` — for command syntax and defaults.

## Working rules

- Keep the mandatory pipeline working at all times. All five bonuses are
  opt-in and must never change the default lexical path.
- The project runs entirely in Docker through `Makefile`. Never instruct the
  user to install Python packages on the host; `pyproject.toml` and `uv.lock`
  must remain valid for `uv sync` / `uv run python -m src`.
- `README.md` stays at the repository root in English with the exact italic 42
  first line. `USER.md` is the user guide.
- Never hardcode corpus paths, dataset paths, question IDs, answers or output
  directories: everything enters through CLI arguments or defaults.
- Every emitted `MinimalSource` must satisfy
  `0 <= first_character_index < last_character_index <= len(text)` and
  `last - first <= 2000`, preserving the `data/raw/vllm-0.10.1/` prefix
  verbatim.
- Never import or execute the moulinette from `src/`.
- Run `make lint` and the relevant tests before declaring a task done, and
  update `.agent-state.json` at the end of every session.
- Canonical index gate: 2,777 files, 26,948 chunks, fingerprint
  `b30d0f01e98ab61e9c08f41d50ee955a401b33b3f3050e00c68d31e6c30909a9`.

## Useful entry points

`README.md` · `USER.md` · `docs/STRUCTURE.md` · `docs/ARCHITECTURE.md` ·
`docs/INDEXING.md` · `docs/RETRIEVAL.md` · `docs/GENERATION.md` ·
`docs/BONUSES.md` · `docs/PERFORMANCE.md` · `docs/DECISIONS.md` · `.agent-state.json`.
