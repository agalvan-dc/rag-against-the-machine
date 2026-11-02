"""Answer-generation stage.

Turns retrieved sources into a grounded answer with Qwen/Qwen3-0.6B. The
context builder re-reads the exact stored spans, the prompt module owns the
templates and the LLM module owns model loading and generation. Keeping these
concerns separate makes prompt iterations possible without touching model or
retrieval code.
"""
