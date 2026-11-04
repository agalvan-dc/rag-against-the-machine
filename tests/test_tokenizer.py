"""Tests for the code-aware tokenizer.

These tests define the public contract of ``src.indexing.tokenizer.Tokenizer``.
They are written before the implementation (step 5) on purpose: the suite is
red until the class exists. The same tokenizer must be used for indexing and
querying so BM25 scores stay comparable.

Contract covered here:
- NFKC normalisation before token extraction.
- Full identifiers plus their ``snake_case``, ``camelCase`` and ``kebab``
  parts.
- Natural-language stopwords removed without destroying code tokens.
- Paths split by ``/``, ``_``, ``-`` and ``.``.
- Query tokenisation deduplicates while indexing keeps term frequencies.
- Chunk tokenisation includes path, symbol and breadcrumb metadata.
"""

from __future__ import annotations

import pytest

from src.chunking.base import Chunk
from src.indexing.tokenizer import Tokenizer

FILE = "data/raw/vllm-0.10.1/vllm/entrypoints/llm.py"


@pytest.fixture()
def tokenizer() -> Tokenizer:
    """Return a tokenizer with the default configuration."""
    return Tokenizer()


def test_default_attributes(tokenizer: Tokenizer) -> None:
    """The default tokenizer exposes its stopwords and stemming settings."""
    assert "the" in tokenizer.stopwords
    assert "what" in tokenizer.stopwords
    assert tokenizer.use_stemming is False
    assert tokenizer.min_stem_length == 6


def test_custom_stopwords_extend_the_defaults() -> None:
    """Extra stopwords are lowercased and added to the default set."""
    custom = Tokenizer(stopwords={"Custom"})

    assert "custom" not in custom.tokenize("custom")
    assert "the" not in custom.tokenize("the")
    assert {"custom", "the"} <= custom.stopwords


def test_invalid_min_stem_length_is_rejected() -> None:
    """A non-positive stemming threshold is invalid."""
    with pytest.raises(ValueError, match="min_stem_length"):
        Tokenizer(min_stem_length=0)


def test_split_identifier_handles_snake_case() -> None:
    """Snake-case identifiers expose each meaningful part."""
    assert Tokenizer.split_identifier("trust_remote_code") == [
        "trust",
        "remote",
        "code",
    ]


def test_split_identifier_handles_camel_case() -> None:
    """CamelCase is split on case boundaries, not after lowercasing."""
    assert Tokenizer.split_identifier("Qwen3ForCausalLM") == [
        "qwen3",
        "for",
        "causal",
        "lm",
    ]


def test_split_identifier_handles_underscores_and_constants() -> None:
    """Leading underscores are ignored and constants keep their parts."""
    assert Tokenizer.split_identifier("_bmm_chunk_fwd_kernel") == [
        "bmm",
        "chunk",
        "fwd",
        "kernel",
    ]
    assert Tokenizer.split_identifier("FP8_MIN") == ["fp8", "min"]


def test_split_identifier_handles_single_letter_camel_parts() -> None:
    """A single-letter camel part is returned by the splitter itself."""
    assert Tokenizer.split_identifier("vLLM") == ["v", "llm"]


def test_tokenize_keeps_full_identifier_and_parts(
    tokenizer: Tokenizer,
) -> None:
    """A snake-case identifier is useful both whole and split."""
    assert tokenizer.tokenize("trust_remote_code") == [
        "trust_remote_code",
        "trust",
        "remote",
        "code",
    ]


def test_tokenize_keeps_camel_case_full_form_and_parts(
    tokenizer: Tokenizer,
) -> None:
    """The full lower-case form survives while parts are added."""
    assert tokenizer.tokenize("Qwen3ForCausalLM") == [
        "qwen3forcausallm",
        "qwen3",
        "causal",
        "lm",
    ]


def test_tokenize_keeps_constants_and_their_parts(
    tokenizer: Tokenizer,
) -> None:
    """Constants such as ``FP8_MIN`` keep the identifier and its parts."""
    assert tokenizer.tokenize("FP8_MIN") == ["fp8_min", "fp8", "min"]


def test_tokenize_keeps_leading_underscore_identifiers(
    tokenizer: Tokenizer,
) -> None:
    """Private kernel names are not stripped of their leading underscore."""
    assert tokenizer.tokenize("_bmm_chunk_fwd_kernel") == [
        "_bmm_chunk_fwd_kernel",
        "bmm",
        "chunk",
        "fwd",
        "kernel",
    ]


def test_single_letter_camel_parts_are_ignored(
    tokenizer: Tokenizer,
) -> None:
    """``vLLM`` keeps the full form and the useful ``llm`` part."""
    assert tokenizer.tokenize("vLLM") == ["vllm", "llm"]


def test_numbers_and_versions_are_preserved(
    tokenizer: Tokenizer,
) -> None:
    """Versions and numeric suffixes remain single searchable terms."""
    assert tokenizer.tokenize("0.10.1 int4") == ["0.10.1", "int4"]


def test_paths_are_split_instead_of_kept_as_one_token(
    tokenizer: Tokenizer,
) -> None:
    """A path is split by separators and never indexed as a whole."""
    tokens = tokenizer.tokenize(FILE)

    assert tokens == [
        "data",
        "raw",
        "vllm",
        "0.10.1",
        "vllm",
        "entrypoints",
        "llm",
        "py",
    ]
    assert FILE not in tokens


def test_natural_stopwords_are_removed(
    tokenizer: Tokenizer,
) -> None:
    """Question words disappear while code identifiers survive."""
    assert tokenizer.tokenize(
        "What is the default value of trust_remote_code?"
    ) == [
        "default",
        "value",
        "trust_remote_code",
        "trust",
        "remote",
        "code",
    ]


def test_negations_and_short_code_tokens_are_preserved(
    tokenizer: Tokenizer,
) -> None:
    """Useful short terms and negations are never treated as stopwords."""
    text = "not no without only all any kv lm fp8 v1 io os id"

    assert tokenizer.tokenize(text) == [
        "not",
        "no",
        "without",
        "only",
        "all",
        "any",
        "kv",
        "lm",
        "fp8",
        "v1",
        "io",
        "os",
        "id",
    ]


def test_punctuation_does_not_create_noise_tokens(
    tokenizer: Tokenizer,
) -> None:
    """Punctuation separates words but is not indexed as a token."""
    assert tokenizer.tokenize("hello, world!") == ["hello", "world"]


def test_nfkc_normalises_ligatures(tokenizer: Tokenizer) -> None:
    """Unicode compatibility characters become their plain equivalent."""
    assert tokenizer.tokenize("ﬁle") == ["file"]


def test_unicode_words_are_preserved(tokenizer: Tokenizer) -> None:
    """Accented documentation words are not dropped."""
    assert tokenizer.tokenize("café") == ["café"]


def test_stemming_is_off_by_default(tokenizer: Tokenizer) -> None:
    """The original word is kept when stemming is disabled."""
    assert tokenizer.tokenize("configuration") == ["configuration"]


def test_indexing_keeps_term_frequencies(
    tokenizer: Tokenizer,
) -> None:
    """Repeated terms stay repeated so BM25 can compute tf."""
    assert tokenizer.tokenize("adapter adapter model") == [
        "adapter",
        "adapter",
        "model",
    ]


def test_query_tokenisation_deduplicates(
    tokenizer: Tokenizer,
) -> None:
    """Query terms are unique but keep their first-seen order."""
    assert tokenizer.tokenize_query("adapter adapter model") == [
        "adapter",
        "model",
    ]


def test_query_and_index_share_the_same_tokenisation(
    tokenizer: Tokenizer,
) -> None:
    """A query is the deduplicated form of the indexing token list."""
    text = "Qwen3ForCausalLM trust_remote_code"

    indexed = tokenizer.tokenize(text)
    queried = tokenizer.tokenize_query(text)

    assert queried == list(dict.fromkeys(indexed))


def test_empty_and_whitespace_text_return_nothing(
    tokenizer: Tokenizer,
) -> None:
    """Empty input never produces tokens."""
    assert tokenizer.tokenize("") == []
    assert tokenizer.tokenize("   \n\t") == []
    assert tokenizer.tokenize_query("") == []


def test_query_with_only_stopwords_returns_nothing(
    tokenizer: Tokenizer,
) -> None:
    """A query made only of stopwords has no searchable terms."""
    assert tokenizer.tokenize_query("What is the of to?") == []


def test_tokenize_chunk_includes_metadata(
    tokenizer: Tokenizer,
) -> None:
    """Chunk tokenisation covers body, path, symbol and breadcrumb."""
    original = "def generate(self):\n    return 1\n"
    chunk = Chunk.from_span(
        original,
        file_path=FILE,
        first=0,
        last=len(original),
        lang="python",
        symbol="LLM.generate",
        breadcrumb="Serving > OpenAI",
    )

    tokens = tokenizer.tokenize_chunk(chunk)

    assert "generate" in tokens
    assert "llm" in tokens
    assert "entrypoints" in tokens
    assert "serving" in tokens
    assert "openai" in tokens


def test_config_is_stable_for_equal_settings() -> None:
    """Two tokenizers with the same options expose the same configuration."""
    assert Tokenizer().config() == Tokenizer().config()


def test_config_changes_with_stopwords_and_stemming() -> None:
    """Settings that change tokenisation change the fingerprint input."""
    base = Tokenizer().config()

    assert Tokenizer(stopwords={"custom"}).config() != base
    assert Tokenizer(use_stemming=True).config() != base
    assert Tokenizer(min_stem_length=4).config() != base
    assert base["version"] == 1
    assert base["use_stemming"] is False
    assert base["min_stem_length"] == 6
    assert len(str(base["stopwords_sha256"])) == 64


def test_repeated_tokenisation_hits_the_cache_without_changing_output() -> None:
    """The per-token cache must be transparent to callers."""
    text = "camelCase snake_case FP8 70B plain words"
    tokenizer = Tokenizer()

    first = tokenizer.tokenize(text)
    second = tokenizer.tokenize(text)

    assert first == second
    assert first == Tokenizer().tokenize(text)


def test_copy_preserves_rules_and_tokenisation() -> None:
    """A copy is an independent tokenizer with the same configuration."""
    original = Tokenizer(use_stemming=True, min_stem_length=4)
    original.tokenize("configuration")

    clone = original.copy()

    assert clone is not original
    assert clone.config() == original.config()
    assert clone.tokenize("configuration") == original.tokenize(
        "configuration"
    )
