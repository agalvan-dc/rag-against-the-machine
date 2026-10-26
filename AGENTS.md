# AGENTS.md

This repository is the 42 project **RAG against the machine**.

## Mandatory bootstrap for every AI session

1. Read `PROJECT_STATE.json` **before doing anything else**. It contains the compact project state, decisions, invariants, next actions and session-update protocol.
2. Read the section of `PLANNING.md` for the current milestone. Do not start a task that is not in the plan without updating the plan first.
3. Read only the relevant section of `THEORY.md` for the concept being implemented.
4. Read `rag.md` only to verify a literal requirement.

## Working rules

- Keep the mandatory pipeline working at all times. Bonuses must be opt-in and must never break default behaviour.
- Never hardcode corpus paths, dataset paths, question IDs, answers or output directories. Everything is a CLI argument.
- Every emitted source must satisfy `0 <= first_character_index < last_character_index <= len(text)` and `last - first <= 2000`.
- Preserve the logical corpus prefix `data/raw/vllm-0.10.1/` verbatim.
- Never import or call the moulinette from `src/`.
- Use `uv` for everything. Regenerate `uv.lock` after changing `pyproject.toml`.
- Run `make lint` and the task's tests before declaring a task done.
- Update `PROJECT_STATE.json` (`last_updated`, `status`, `key_decisions`, `next_actions`) at the end of every session.

## Useful entry points

- `THEORY.md` — complete theory, including all five bonuses.
- `PLANNING.md` — chapter-by-chapter task breakdown with acceptance criteria.
- `PROJECT_STATE.json` — machine-readable state and decisions.
