# Generation

This document defines the completed augmentation and generation stages: exact
span reading, token-budgeted context, grounded prompting, deterministic CPU
inference and the controlled fallback.

```mermaid
flowchart LR
    S["MinimalSource list<br/>from Retriever"] --> READ["read_source_text<br/>UTF-8 errors=replace<br/>exact half-open span"]
    READ --> PACK["build_context<br/>numbered snippets + token budget"]
    TOK["Qwen3 tokenizer"] -. "exact token counts" .-> PACK
    PACK --> MSG["build_messages / build_prompt_text<br/>non-thinking chat template"]
    MSG --> GEN["QwenGenerator.generate<br/>do_sample=False · CPU"]
    GEN --> ANS["Grounded answer"]
    PACK -. "empty / model failure" .-> FB["_fallback_answer<br/>evidence preview, no traceback"]
```

## 1. Augmentation (`src/generation/context.py`)

`read_source_text` re-reads each source span from the corpus with the same
UTF-8 `errors="replace"` policy used during indexing, clamps/validates
`[first, last)` and caps each snippet at `DEFAULT_MAX_CONTEXT_CHARS = 2000`.

`build_context` numbers snippets in retrieval order and packs them into
`max_total_tokens` (default `1536`):

- When a Hugging Face tokenizer is supplied, token counts come from
  `encode(text, add_special_tokens=False)` and truncation decodes the exact
  prefix of token ids (never an arbitrary UTF-8 cut).
- Without a tokenizer, a deterministic `~4 chars/token` estimate is used as a
  safe fallback.
- Sources that fail to read are skipped with `truncated = True` instead of
  aborting the batch.
- Each `ContextSnippet` keeps its `MinimalSource`, char count, token count and
  index, so citations `[1]`, `[2]`, ... remain valid.

The context reads **only** the retrieved spans; it never opens
`AnsweredQuestions` or ground-truth answers.

## 2. Prompting (`src/generation/prompt.py`)

`render_context` emits one block per snippet:

```
[1] data/raw/vllm-0.10.1/<path> [first:last]
<exact span text>
```

The system prompt instructs the model to answer *only* from the provided
context, to say so clearly when the context is insufficient, and never to
invent facts, paths, APIs or behaviour. The user message contains the question,
the numbered context and explicit grounding instructions.

`build_prompt_text` applies the tokenizer chat template with
`enable_thinking=False` (Qwen3 non-thinking mode), falling back to a plain
rendered prompt when the template does not accept that argument.

## 3. Model and deterministic generation (`src/generation/llm.py`)

`GenerationConfig` fixes `model_name = "Qwen/Qwen3-0.6B"`, `max_new_tokens =
256`, `max_context_tokens = 1536`, `device = "cpu"`. `QwenGenerator` loads the
tokenizer and `AutoModelForCausalLM` lazily on first use, sets `model.eval()`,
and generates with `do_sample=False` (`temperature=None`, `top_p=None`) inside
`torch.inference_mode()`. Only the newly generated token ids are decoded and
stripped.

`answer(query, sources, project_root=".")` orchestrates the whole path:

1. Attempt lazy model load; if it fails, keep `tokenizer = None`.
2. Build the context with the real tokenizer when available.
3. If there are no snippets, return the controlled "not enough context"
   fallback.
4. Render the prompt, generate, and return the stripped answer.
5. On any generation exception or empty output, return
   `_fallback_answer`: a short evidence preview from the first two snippets
   (≤ 500 chars). No traceback ever reaches the user.

Warm the model cache once with `make model-warmup`; override the model via
`make model-warmup MODEL=...` only when mandatory Qwen3-0.6B still works.

## 4. Batch path and output contract

```mermaid
sequenceDiagram
    participant CLI as RagCLI.answer_dataset
    participant AP as AnswerPipeline
    participant G as QwenGenerator
    participant IO as utils.io
    CLI->>AP: run(student_search_results_path, save_directory)
    AP->>IO: load + validate StudentSearchResults JSON
    loop each question (tqdm)
        AP->>G: answer(question, retrieved_sources)
        G-->>AP: MinimalAnswer
    end
    AP->>IO: validate + atomic write StudentSearchResultsAndAnswer
    AP-->>CLI: saved path
```

One model instance is reused across the batch; question ids from the input are
preserved; each `MinimalAnswer` carries its `question`, `retrieved_sources` and
generated `answer`. `make answer` and `make answer-dataset` are the canonical
entry points (see [`USER.md`](../USER.md)).
