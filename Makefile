# ============================================================================ #
#  RAG against the machine — Makefile                                          #
#                                                                              #
#  Mandatory rules (Chapter V.2): install, run, debug, clean, lint,            #
#  lint-strict. Everything else is a convenience target.                        #
#                                                                              #
#  Local-first: the evaluator runs `uv sync` and `uv run` directly on the       #
#  host. Docker targets are opt-in and never required for the mandatory flow.   #
# ============================================================================ #

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

UV          ?= uv
PYTHON      ?= python
IMAGE       ?= rag-against-the-machine
CONTAINER   ?= rag-dev
HF_CACHE    ?= $(HOME)/.cache/huggingface
UV_CACHE    ?= $(HOME)/.cache/uv

# Hugging Face cache used by the host commands (models are ~1.5 GB). Exporting
# it makes `uv run` inherit the value, which is what transformers/huggingface_hub
# read. Override it when the home partition is small:
#   make answer Q="..." HF_HOME=/path/to/big/disk/hf
HF_HOME     ?= $(HF_CACHE)
export HF_HOME

# Retrieval / pipeline defaults. Override from the command line, e.g.:
#   make index MAX_CHUNK_SIZE=1200 INDEX_ARGS=--incremental
MAX_CHUNK_SIZE ?= 2000
K              ?= 10
SCOPE          ?= UnansweredQuestions
DATASET        ?= data/datasets/UnansweredQuestions/dataset_docs_public.json
SR             ?= data/output/search_results/$(SCOPE)/dataset_docs_public.json
GT             ?= data/datasets/AnsweredQuestions/dataset_docs_public.json
HOST           ?= 127.0.0.1
PORT           ?= 8000

# Commands that accept free-form arguments (Fire):
#   make run ARGS="search \"LoRA\" --k 5"
ARGS ?=
INDEX_ARGS ?=
SEARCH_ARGS ?=

# ---------------------------------------------------------------------------- #
#  Help                                                                        #
# ---------------------------------------------------------------------------- #
.PHONY: help
help: ## Show this help
	@echo "RAG against the machine"
	@echo ""
	@echo "Usage: make <target> [VAR=value ...]"
	@echo ""
	@grep -E '^[a-zA-Z0-9_.-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1;32m%-18s\033[0m %s\n", $$1, $$2}' \
		|| true
	@echo ""
	@echo "Examples:"
	@echo "  make install"
	@echo "  make setup-data"
	@echo "  make index MAX_CHUNK_SIZE=1200"
	@echo "  make search Q='How to configure the OpenAI server?' K=5"
	@echo "  make search-dataset DATASET=data/datasets/UnansweredQuestions/dataset_docs_public.json"
	@echo "  make docker-build && make docker-run ARGS='search \"LoRA\" --k 5'"

# ---------------------------------------------------------------------------- #
#  Mandatory rules                                                             #
# ---------------------------------------------------------------------------- #
.PHONY: install
install: ## Install dependencies with uv (host)
	$(UV) sync --all-groups
	@echo "Dependencies installed. Run 'make setup-data' once."

.PHONY: run
run: ## Run the CLI: make run ARGS="search ... --k 5"
	$(UV) run $(PYTHON) -m src $(ARGS)

.PHONY: debug
debug: ## Run the CLI under pdb: make debug ARGS="search ..."
	$(UV) run $(PYTHON) -m pdb -m src $(ARGS)

.PHONY: clean
clean: ## Remove Python caches and temporary build artifacts
	@find . -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
	@find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true
	@rm -rf .mypy_cache .pytest_cache .ruff_cache build dist *.egg-info 2>/dev/null || true
	@echo "Caches cleaned."

.PHONY: lint
lint: ## flake8 + mypy with the mandatory flags
	$(UV) run flake8 src tests
	$(UV) run mypy src tests \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs

.PHONY: lint-strict
lint-strict: ## flake8 + mypy --strict
	$(UV) run flake8 src tests
	$(UV) run mypy src tests --strict

# ---------------------------------------------------------------------------- #
#  Lock / data / model                                                         #
# ---------------------------------------------------------------------------- #
.PHONY: lock
lock: ## Regenerate uv.lock
	$(UV) lock

.PHONY: setup-data
setup-data: ## Populate data/ from tools/ (idempotent)
	@mkdir -p data/raw \
		data/datasets/AnsweredQuestions \
		data/datasets/UnansweredQuestions \
		data/processed \
		data/output/search_results \
		data/output/search_results_and_answer
	@if [ ! -d data/raw/vllm-0.10.1 ]; then \
		echo "Copying corpus to data/raw/vllm-0.10.1 ..."; \
		cp -a tools/vllm-0.10.1 data/raw/; \
	fi
	@if [ -d tools/datasets_public/public/AnsweredQuestions ]; then \
		cp -a tools/datasets_public/public/AnsweredQuestions/. \
			data/datasets/AnsweredQuestions/; \
	fi
	@if [ -d tools/datasets_public/public/UnansweredQuestions ]; then \
		cp -a tools/datasets_public/public/UnansweredQuestions/. \
			data/datasets/UnansweredQuestions/; \
	fi
	@echo "Data layout ready:"
	@echo "  corpus:   data/raw/vllm-0.10.1"
	@echo "  datasets: data/datasets/{Answered,Unanswered}Questions"

.PHONY: model-warmup
model-warmup: ## Download/cache Qwen3-0.6B and the embedding model
	$(UV) run $(PYTHON) -c "from transformers import AutoTokenizer, AutoModelForCausalLM; \
AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B'); \
AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B', dtype='auto'); \
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('all-MiniLM-L6-v2'); \
print('Models cached in HF_HOME')"

# ---------------------------------------------------------------------------- #
#  Index / search / answer / evaluate                                          #
# ---------------------------------------------------------------------------- #
.PHONY: index
index: ## Build the index: make index MAX_CHUNK_SIZE=1200 [INDEX_ARGS=--incremental]
	$(UV) run $(PYTHON) -m src index \
		--max_chunk_size $(MAX_CHUNK_SIZE) $(INDEX_ARGS)

.PHONY: search
search: ## Single query: make search Q="..." K=5
	@if [ -z "$(strip $(Q))" ]; then \
		echo "usage: make search Q='your question' [K=5]" >&2; exit 2; \
	fi
	$(UV) run $(PYTHON) -m src search "$(Q)" --k $(K) $(SEARCH_ARGS)

.PHONY: search-dataset
search-dataset: ## Batch search: make search-dataset DATASET=... K=10 SCOPE=...
	$(UV) run $(PYTHON) -m src search_dataset \
		--dataset_path "$(DATASET)" \
		--k $(K) \
		--save_directory "data/output/search_results/$(SCOPE)"

.PHONY: search-docs
search-docs: ## Search the public docs dataset
	$(MAKE) search-dataset \
		DATASET=data/datasets/UnansweredQuestions/dataset_docs_public.json \
		SCOPE=UnansweredQuestions

.PHONY: search-code
search-code: ## Search the public code dataset
	$(MAKE) search-dataset \
		DATASET=data/datasets/UnansweredQuestions/dataset_code_public.json \
		SCOPE=UnansweredQuestions

.PHONY: answer
answer: ## Single answer: make answer Q="..." K=5
	@if [ -z "$(strip $(Q))" ]; then \
		echo "usage: make answer Q='your question' [K=5]" >&2; exit 2; \
	fi
	$(UV) run $(PYTHON) -m src answer "$(Q)" --k $(K)

.PHONY: answer-dataset
answer-dataset: ## Generate answers: make answer-dataset SR=... SCOPE=...
	$(UV) run $(PYTHON) -m src answer_dataset \
		--student_search_results_path "$(SR)" \
		--save_directory "data/output/search_results_and_answer/$(SCOPE)"

.PHONY: evaluate
evaluate: ## Local recall@k: make evaluate SR=... GT=...
	$(UV) run $(PYTHON) -m src evaluate \
		--student_search_results_path "$(SR)" \
		--dataset_path "$(GT)" \
		--k $(K)

.PHONY: serve
serve: ## Bonus 5: local HTTP API
	$(UV) run $(PYTHON) -m src serve --host $(HOST) --port $(PORT)

.PHONY: pipeline
pipeline: ## setup-data + index + search both public datasets (sequential)
	$(MAKE) setup-data
	$(MAKE) index
	$(MAKE) search-docs
	$(MAKE) search-code
	@echo "Pipeline search outputs:"
	@find data/output/search_results -name "*.json" -print

# ---------------------------------------------------------------------------- #
#  Tests                                                                       #
# ---------------------------------------------------------------------------- #
.PHONY: test
test: ## Run the full test suite
	$(UV) run pytest

.PHONY: test-fast
test-fast: ## Run tests except slow ones
	$(UV) run pytest -m "not slow"

.PHONY: coverage
coverage: ## Run tests with coverage
	$(UV) run pytest --cov=src --cov-report=term-missing

# ---------------------------------------------------------------------------- #
#  Docker (optional)                                                           #
# ---------------------------------------------------------------------------- #
.PHONY: docker-build
docker-build: ## Build the CPU Docker image
	@mkdir -p "$(HF_CACHE)" "$(UV_CACHE)"
	docker build -t $(IMAGE) .

.PHONY: docker-run
docker-run: ## Run the CLI in Docker: make docker-run ARGS="search \"LoRA\" --k 5"
	@mkdir -p "$(HF_CACHE)" "$(UV_CACHE)"
	docker run --rm -it \
		--user "$$(id -u):$$(id -g)" \
		-e HOME=/tmp \
		-e HF_HOME=/cache/huggingface \
		-e PYTHONDONTWRITEBYTECODE=1 \
		-v "$$(pwd):/app:z" \
		-v "$(HF_CACHE):/cache/huggingface:z" \
		-v "$(UV_CACHE):/cache/uv:z" \
		--name $(CONTAINER) \
		$(IMAGE) \
		uv run --no-sync python -m src $(ARGS)

.PHONY: docker-shell
docker-shell: ## Open a shell in the Docker image
	@mkdir -p "$(HF_CACHE)" "$(UV_CACHE)"
	docker run --rm -it \
		--user "$$(id -u):$$(id -g)" \
		-e HOME=/tmp \
		-e HF_HOME=/cache/huggingface \
		-v "$$(pwd):/app:z" \
		-v "$(HF_CACHE):/cache/huggingface:z" \
		-v "$(UV_CACHE):/cache/uv:z" \
		--name $(CONTAINER) \
		--entrypoint /bin/bash \
		$(IMAGE)

.PHONY: docker-debug
docker-debug: ## Run the CLI under pdb in Docker
	@mkdir -p "$(HF_CACHE)" "$(UV_CACHE)"
	docker run --rm -it \
		--user "$$(id -u):$$(id -g)" \
		-e HOME=/tmp \
		-e HF_HOME=/cache/huggingface \
		-e PYTHONDONTWRITEBYTECODE=1 \
		-v "$$(pwd):/app:z" \
		-v "$(HF_CACHE):/cache/huggingface:z" \
		-v "$(UV_CACHE):/cache/uv:z" \
		--name $(CONTAINER) \
		$(IMAGE) \
		uv run --no-sync python -m pdb -m src $(ARGS)

.PHONY: docker-lint
docker-lint: ## flake8 + mypy inside Docker
	docker run --rm \
		--user "$$(id -u):$$(id -g)" \
		-e HOME=/tmp \
		-v "$$(pwd):/app:z" \
		$(IMAGE) \
		bash -c "flake8 src tests && mypy src tests \
			--warn-return-any \
			--warn-unused-ignores \
			--ignore-missing-imports \
			--disallow-untyped-defs \
			--check-untyped-defs"

.PHONY: docker-test
docker-test: ## Run pytest inside Docker
	docker run --rm \
		--user "$$(id -u):$$(id -g)" \
		-e HOME=/tmp \
		-v "$$(pwd):/app:z" \
		$(IMAGE) \
		uv run --no-sync pytest

.PHONY: docker-clean
docker-clean: ## Remove the image and container
	-@docker rm -f $(CONTAINER) 2>/dev/null || true
	-@docker rmi -f $(IMAGE) 2>/dev/null || true

# ---------------------------------------------------------------------------- #
#  Deep clean (destructive)                                                    #
# ---------------------------------------------------------------------------- #
.PHONY: fclean
fclean: clean docker-clean ## Remove index, outputs, venv, image and containers
	@rm -rf data/processed data/output .venv
	@echo "Index, outputs and venv removed. data/raw and datasets were kept."
	@echo "Use 'rm -rf data/raw $(HF_CACHE) $(UV_CACHE)' only if you really want"
	@echo "to delete the corpus and the model/package caches."
