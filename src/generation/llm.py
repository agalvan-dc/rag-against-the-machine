"""Qwen/Qwen3-0.6B loading and text generation.

Loads the tokenizer and ``AutoModelForCausalLM`` lazily on first use with a
CPU-friendly dtype, applies the chat template in non-thinking mode, generates
deterministically and returns the answer text.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.generation.context import BuiltContext, build_context
from src.generation.prompt import build_prompt_text
from src.models import MinimalSource

DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Configuration for deterministic local generation."""

    model_name: str = DEFAULT_MODEL_NAME
    max_new_tokens: int = 256
    max_context_tokens: int = 1536
    device: str = "cpu"


class QwenGenerator:
    """Lazy local generator backed by a Hugging Face causal LM."""

    def __init__(self, config: GenerationConfig | None = None) -> None:
        """Store config without loading model weights."""
        self.config = config or GenerationConfig()
        self._tokenizer: Any = None
        self._model: Any = None

    def load(self) -> None:
        """Load tokenizer/model once. Safe to call multiple times."""
        if self._tokenizer is not None and self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        model = AutoModelForCausalLM.from_pretrained(self.config.model_name)
        model.to(self.config.device)
        model.eval()
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self._tokenizer = tokenizer
        self._model = model

    def generate(self, prompt_text: str) -> str:
        """Generate answer text from an already-rendered prompt."""
        self.load()
        assert self._tokenizer is not None
        assert self._model is not None

        import torch

        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        inputs = {key: value.to(self.config.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        prompt_len = int(inputs["input_ids"].shape[-1])
        generated = output_ids[0][prompt_len:]
        text = str(self._tokenizer.decode(generated, skip_special_tokens=True)).strip()
        return text

    def _fallback_answer(self, query: str, context: BuiltContext) -> str:
        if not context.snippets:
            return (
                "I could not find enough relevant context in the indexed sources "
                f"to answer: {query.strip()}"
            )
        preview = " ".join(" ".join(s.text.split()) for s in context.snippets[:2])
        preview = preview[:500].strip()
        return (
            "I could not generate a model answer. Based on the retrieved "
            f"context, the most relevant evidence is: {preview}"
        )

    def answer(
        self,
        query: str,
        sources: list[MinimalSource],
        *,
        project_root: str | Path = ".",
    ) -> str:
        """Build context, render prompt, generate, and return an answer.

        Must not crash on empty context/model oddities; return a controlled
        fallback answer when generation is empty or unavailable.
        """
        tokenizer = None
        try:
            self.load()
            tokenizer = self._tokenizer
        except Exception:
            tokenizer = None

        context = build_context(
            sources,
            project_root=project_root,
            max_total_tokens=self.config.max_context_tokens,
            tokenizer=tokenizer,
        )
        if not context.snippets:
            return self._fallback_answer(query, context)

        try:
            prompt = build_prompt_text(tokenizer, query, context)
            answer = self.generate(prompt)
        except Exception:
            return self._fallback_answer(query, context)

        if not isinstance(answer, str) or not answer.strip():
            return self._fallback_answer(query, context)
        return answer.strip()
