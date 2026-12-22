"""Prompt templates for grounded answering.

Contains the system and user templates, the numbered-context format, the
instruction to answer only from the provided sources and the handling needed
to disable Qwen3 thinking mode (``enable_thinking=False`` or ``/no_think``).
"""

from __future__ import annotations

from src.generation.context import BuiltContext

DEFAULT_SYSTEM_PROMPT = (
    "You are a grounded RAG assistant. Answer the user's question using only "
    "the provided context snippets. If the context does not contain enough "
    "information, say so clearly. Do not invent facts, file paths, APIs, or "
    "behavior that are not supported by the context."
)


def render_context(context: BuiltContext) -> str:
    """Render numbered snippets into the context block passed to the model."""
    blocks: list[str] = []
    for snippet in context.snippets:
        source = snippet.source
        header = (
            f"[{snippet.index}] {source.file_path} "
            f"[{source.first_character_index}:{source.last_character_index}]"
        )
        blocks.append(f"{header}\n{snippet.text}")
    return "\n\n".join(blocks)


def build_messages(
    query: str,
    context: BuiltContext,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build chat messages for a grounded answer.

    The user content must include the question and numbered context. The
    instructions must forbid using knowledge outside the provided sources.
    """
    rendered_context = render_context(context) or "(no context provided)"
    user_content = (
        "Answer the question using only the context below.\n\n"
        f"Question:\n{query.strip()}\n\n"
        f"Context:\n{rendered_context}\n\n"
        "Instructions:\n"
        "- Use only the context above.\n"
        "- If the answer is not in the context, say that the context is insufficient.\n"
        "- When useful, mention which source number supports the answer."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def build_prompt_text(
    tokenizer: object,
    query: str,
    context: BuiltContext,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Apply the tokenizer chat template in non-thinking mode.

    Use ``enable_thinking=False`` when supported by the tokenizer template.
    """
    messages = build_messages(query, context, system_prompt=system_prompt)
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if apply_chat_template is None:
        return (
            f"{system_prompt}\n\n"
            f"Question:\n{query}\n\n"
            f"Context:\n{render_context(context)}\n\nAnswer:"
        )
    try:
        return str(
            apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
