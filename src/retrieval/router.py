"""Optional docs/code index routing.

Maintains separate lexical indexes for documentation and code and chooses the
most likely one from the query, falling back to a merged search when the
intent is ambiguous. This behaviour is optional and must stay behind an
explicit flag; the default single-index path is enough for the mandatory
thresholds unless tuning shows otherwise.

Used by: ``src.retrieval.retriever`` when a routed method is requested, and by
ablation experiments.
"""
