# Generated data layout

Everything in this directory is generated locally and ignored by git. Do not
commit corpus files, indexes, model weights or outputs.

`make setup-data` builds the layout the evaluator expects:

```
data/raw/vllm-0.10.1/        corpus copied from tools/vllm-0.10.1/
data/datasets/AnsweredQuestions/    ground-truth datasets
data/datasets/UnansweredQuestions/  questions to search/answer
data/processed/              index written by `make index`
data/output/search_results/<Scope>/              search_dataset JSON
data/output/search_results_and_answer/<Scope>/   answer_dataset JSON
```

The corpus prefix `data/raw/vllm-0.10.1/` is part of the output contract and
must be preserved verbatim in every `MinimalSource.file_path`.
