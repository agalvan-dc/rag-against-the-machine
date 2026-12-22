"""Build the model context from retrieved sources.

Re-reads each half-open span from disk with the same UTF-8
``errors="replace"`` policy used during indexing, numbers the snippets and
packs them into the token budget of Qwen3-0.6B. When a Hugging Face tokenizer
is provided, token counts and truncation are exact; otherwise a deterministic
character estimate is used. Keeps the mapping from each numbered snippet back
to its ``MinimalSource`` so citations stay valid.

Must never read the ground-truth answer or the AnsweredQuestions datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.models import MinimalSource
from src.utils.io import read_text

DEFAULT_MAX_CONTEXT_CHARS = 2000


@dataclass(frozen=True, slots=True)
class ContextSnippet:
    """One numbered source snippet passed to the prompt builder."""

    index: int
    source: MinimalSource
    text: str
    char_count: int
    estimated_tokens: int


@dataclass(frozen=True, slots=True)
class BuiltContext:
    """Packed context ready to render into a prompt."""

    snippets: list[ContextSnippet]
    total_chars: int
    total_estimated_tokens: int
    truncated: bool


def _estimate_tokens(text: str) -> int:
    # Cheap deterministic estimate: ~4 chars/token, minimum 1 for non-empty.
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _count_tokens(text: str, tokenizer: Any | None) -> int:
    if not text:
        return 0
    if tokenizer is None:
        return _estimate_tokens(text)
    encode = getattr(tokenizer, "encode", None)
    if encode is None:
        return _estimate_tokens(text)
    try:
        ids = encode(text, add_special_tokens=False)
    except TypeError:
        ids = encode(text)
    return max(0, len(ids))


def _truncate_to_tokens(text: str, max_tokens: int, tokenizer: Any | None) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if tokenizer is None:
        return text[: max(1, max_tokens * 4)]
    encode = getattr(tokenizer, "encode", None)
    decode = getattr(tokenizer, "decode", None)
    if encode is None or decode is None:
        return text[: max(1, max_tokens * 4)]
    try:
        ids = list(encode(text, add_special_tokens=False))
    except TypeError:
        ids = list(encode(text))
    if len(ids) <= max_tokens:
        return text
    return str(decode(ids[:max_tokens], skip_special_tokens=True)).strip()


def read_source_text(
    source: MinimalSource,
    *,
    project_root: str | Path = ".",
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Read the exact half-open span for a source from disk.

    Uses UTF-8 with ``errors="replace"`` and clamps/validates the span.
    """
    if not 1 <= max_chars <= DEFAULT_MAX_CONTEXT_CHARS:
        raise ValueError(
            f"max_chars must be between 1 and {DEFAULT_MAX_CONTEXT_CHARS}."
        )
    root = Path(project_root).expanduser()
    path = root / source.file_path
    text = read_text(path)

    first = max(0, source.first_character_index)
    last = min(len(text), source.last_character_index)
    if first >= last:
        raise ValueError(
            f"Invalid source span [{source.first_character_index}, "
            f"{source.last_character_index}) for {source.file_path!r}."
        )

    snippet = text[first:last]
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars]
    return snippet


def build_context(
    sources: list[MinimalSource],
    *,
    project_root: str | Path = ".",
    max_chars_per_source: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_total_tokens: int | None = None,
    tokenizer: Any | None = None,
) -> BuiltContext:
    """Read sources, number them, and pack them into a context budget.

    Truncation is token-based when a tokenizer or budget is provided. When a
    tokenizer is available its token ids define the cut boundary; otherwise a
    deterministic character estimate is used as a safe fallback.
    """
    if max_total_tokens is not None and max_total_tokens < 0:
        raise ValueError("max_total_tokens must be non-negative.")

    snippets: list[ContextSnippet] = []
    total_chars = 0
    total_estimated_tokens = 0
    truncated = False

    for number, source in enumerate(sources, start=1):
        try:
            text = read_source_text(
                source,
                project_root=project_root,
                max_chars=max_chars_per_source,
            )
        except (OSError, ValueError):
            truncated = True
            continue

        token_count = _count_tokens(text, tokenizer)
        if (
            max_total_tokens is not None
            and snippets
            and total_estimated_tokens + token_count > max_total_tokens
        ):
            remaining = max_total_tokens - total_estimated_tokens
            if remaining > 0:
                text = _truncate_to_tokens(text, remaining, tokenizer)
                token_count = _count_tokens(text, tokenizer)
                if text:
                    snippets.append(
                        ContextSnippet(
                            index=number,
                            source=source,
                            text=text,
                            char_count=len(text),
                            estimated_tokens=token_count,
                        )
                    )
                    total_chars += len(text)
                    total_estimated_tokens += token_count
            truncated = True
            break
        if (
            max_total_tokens is not None
            and token_count > max_total_tokens
            and not snippets
        ):
            text = _truncate_to_tokens(text, max_total_tokens, tokenizer)
            token_count = _count_tokens(text, tokenizer)
            truncated = True

        snippet = ContextSnippet(
            index=number,
            source=source,
            text=text,
            char_count=len(text),
            estimated_tokens=token_count,
        )
        snippets.append(snippet)
        total_chars += snippet.char_count
        total_estimated_tokens += snippet.estimated_tokens

        if max_total_tokens is not None and total_estimated_tokens >= max_total_tokens:
            truncated = len(sources) > number
            break

    return BuiltContext(
        snippets=snippets,
        total_chars=total_chars,
        total_estimated_tokens=total_estimated_tokens,
        truncated=truncated,
    )
