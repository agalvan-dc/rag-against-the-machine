"""Code-aware tokenizer shared by indexing and querying.

Normalises text with NFKC and lowercase, extracts identifiers and numbers,
splits ``snake_case``, ``camelCase`` and ``kebab-case`` while keeping both the
full token and its parts, removes natural-language stopwords and adds path,
symbol and breadcrumb tokens. Code identifiers such as
``Qwen3ForCausalLM`` or ``trust_remote_code`` must survive as useful terms.

The exact same function must tokenise chunks and queries, otherwise BM25
scores become inconsistent.

Used by: ``src.indexing.lexical`` and ``src.retrieval.retriever``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

from src.chunking import Chunk
import src.utils as utils

class Tokenizer:
    def __init__(self,
                 *,
                 stopwords: Iterable[str] | None = None,
                 use_steming: bool = False,
                 min_stem_length: int = 6,
                 ) -> None:
        self._stopwords = stopwords
        self._use_steming = use_steming
        self._min_stem_length = min_stem_length

    DEFAULT_STOPWORDS: ClassVar[frozenset[str]]
    stopwords: frozenset[str]
    use_steming: bool
    min_stem_length: int

    def tokenize(self, text: str) -> list[str]:
        tokenized_text = utils.normalize_unicode(text).lower()
        tokens = [tokenized_text]
        for word in tokenized_text.strip().split("_"):
            if word in self.stopwords:
                continue
            else:
                tokens.append(word)
        return tokens


    def tokenize_query(self, text: str) -> list[str]:
        tokens = self.tokenize(text)
        return (list(set(tokens)))

    def tokenize_chunk(self, chunk: Chunk) -> list[str]:
        ...

    @staticmethod
    def split_identifier(token: str) -> list[str]:
        tokenized_text = utils.normalize_unicode(text).lower()
        tokens = tokenized_text.strip().split("_")
        return tokens
