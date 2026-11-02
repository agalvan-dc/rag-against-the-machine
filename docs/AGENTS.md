# AGENTS.md

This repository is the 42 project **RAG against the machine**.

## Mandatory bootstrap for every AI session

1. Read `docs/PROJECT_STATE.json` **before doing anything else**. It contains the compact project state, decisions, invariants, next actions and session-update protocol.
2. Read the section of `docs/PLANNING.md` for the current milestone. Do not start a task that is not in the plan without updating the plan first.
3. Read only the relevant section of `docs/THEORY.md` for the concept being implemented.
4. Read `docs/rag.md` only to verify a literal requirement.
5. If the task touches indexing, read `docs/NEXT_STEPS.md` for the current step-by-step guide.

## Working rules

- Keep the mandatory pipeline working at all times. Bonuses must be opt-in and must never break default behaviour.
- The project runs entirely in Docker through the `Makefile`. The host only needs `make` and `docker`; never instruct the user to install Python packages on the host.
- `pyproject.toml` and `uv.lock` must remain valid because the evaluator runs `uv sync` / `uv run python -m src` directly.
- `README.md` must live at the repository root: the subject requires it there and its first line must be the exact italic 42 line.
- Never hardcode corpus paths, dataset paths, question IDs, answers or output directories. Everything is a CLI argument.
- Every emitted source must satisfy `0 <= first_character_index < last_character_index <= len(text)` and `last - first <= 2000`.
- Preserve the logical corpus prefix `data/raw/vllm-0.10.1/` verbatim.
- Never import or call the moulinette from `src/`.
- Use `uv` for everything. Regenerate `uv.lock` after changing `pyproject.toml`.
- Run `make lint` and the task's tests before declaring a task done.
- Update `docs/PROJECT_STATE.json` (`last_updated`, `status`, `key_decisions`, `next_actions`) at the end of every session.

## Useful entry points

- `README.md` — root README required by the subject (English, Chapter VIII sections).
- `docs/PROJECT_STATE.json` — machine-readable state and decisions.
- `docs/NEXT_STEPS.md` — current state and the exact next implementation steps.
- `docs/PLANNING.md` — chapter-by-chapter task breakdown with acceptance criteria; includes the plain-language indexing guide.
- `docs/THEORY.md` — complete theory, including all five bonuses.
- `docs/rag.md` — the authoritative subject.
