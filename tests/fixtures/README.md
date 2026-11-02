# Test fixtures

Small synthetic files used by the chunker, tokenizer and index tests live in
this directory. They must stay tiny (a few lines each), deterministic and free
of secrets. Do not copy the real vLLM corpus here.

Planned fixtures:

- `sample.py`: functions, a class, decorators, imports and a long line.
- `broken.py`: invalid Python used to test the line-window fallback.
- `sample.md`: nested headings, lists, a table and fenced code blocks
  containing `#` characters that must not be treated as headings.
- `sample.txt`, `sample.yaml`, `sample.json`: generic text/config inputs.
- `unicode.py` / `unicode.md`: accents and emoji before a symbol, to verify
  the byte-column to character-offset conversion.

Ground-truth datasets and the corpus are never fixtures: tests that need them
are marked `integration` and skipped when `data/` is absent.
