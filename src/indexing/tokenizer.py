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
