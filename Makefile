# ============================================================================ #
#  RAG against the machine - container-only Makefile                           #
#                                                                              #
#  Every target runs inside Docker. Nothing is executed with a host Python,    #
#  uv, flake8, mypy or pytest: the host only needs `make` and `docker`.        #
#                                                                              #
#  The official evaluator still runs `uv sync` / `uv run` directly on the      #
#  host, so pyproject.toml and uv.lock remain the source of truth. This        #
#  Makefile simply wraps those commands in a reproducible CPU-only image.      #
# ============================================================================ #

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

DOCKER         ?= docker
IMAGE          ?= rag-against-the-machine:latest
CONTAINER      ?= rag-against-the-machine
DOCKER_BUILD_ARGS ?=

# Host UID/GID are baked into the image so files created in the bind mount
# (index, outputs, caches) are owned by the developer, not by root.
HOST_UID       := $(shell id -u)
HOST_GID       := $(shell id -g)

# Rootless Docker maps the container's root user to the host developer, so the
# image must run as root there (arbitrary host UIDs are not mappable and would
# make chown fail with EINVAL). A rootful daemon uses the host UID/GID instead.
DOCKER_ROOTLESS := $(shell $(DOCKER) info --format '{{json .SecurityOptions}}' \
	2>/dev/null | grep -q rootless && echo 1)
ifeq ($(DOCKER_ROOTLESS),1)
IMAGE_UID      := 0
IMAGE_GID      := 0
else
IMAGE_UID      := $(HOST_UID)
IMAGE_GID      := $(HOST_GID)
endif

# Persistent caches live on the host and are mounted into the container.
# Override them when the home partition is small:
#   make index HF_CACHE=/mnt/big/rag-hf
HF_CACHE       ?= $(HOME)/.cache/huggingface
UV_CACHE       ?= $(HOME)/.cache/uv

# Runtime flags shared by every non-interactive container.
DOCKER_RUN_FLAGS = --rm --init \
	-e PYTHONDONTWRITEBYTECODE=1 \
	-e PYTHONUNBUFFERED=1 \
	-e HF_HOME=/cache/huggingface \
	-e HF_HUB_DISABLE_TELEMETRY=1 \
	-e TOKENIZERS_PARALLELISM=false \
	-e UV_LINK_MODE=copy \
	-v "$(CURDIR):/app:z" \
	-v "$(HF_CACHE):/cache/huggingface:z" \
	-v "$(UV_CACHE):/cache/uv:z" \
	-w /app

DOCKER_RUN     = $(DOCKER) run $(DOCKER_RUN_FLAGS) $(IMAGE)
DOCKER_RUN_TTY = $(DOCKER) run -it $(DOCKER_RUN_FLAGS) $(IMAGE)

# Inside the image the environment is already synced at build time, so there
# is no need (and no right) to sync again at runtime.
APP            = uv run --no-sync --frozen python -m src

# --------------------------------------------------------------------------- #
#  Pipeline defaults (override on the command line)                           #
# --------------------------------------------------------------------------- #
MAX_CHUNK_SIZE ?= 2000
K              ?= 10
SCOPE          ?= UnansweredQuestions
DATASET        ?= data/datasets/UnansweredQuestions/dataset_docs_public.json
SR             ?= data/output/search_results/$(SCOPE)/dataset_docs_public.json
GT             ?= data/datasets/AnsweredQuestions/dataset_docs_public.json
PORT           ?= 8000
BIND           ?= 127.0.0.1

ARGS           ?=
INDEX_ARGS     ?=
SEARCH_ARGS    ?=
STATS_ARGS     ?=
CHUNK_ARGS     ?=

# Mypy flags mandated by rag.md Chapter V.2.
MYPY_FLAGS = --warn-return-any \
	--warn-unused-ignores \
	--ignore-missing-imports \
	--disallow-untyped-defs \
	--check-untyped-defs

help: ## Show this help
	@echo "RAG against the machine (container-only)"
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
	@echo "  make stats"
	@echo "  make search Q='How to configure the OpenAI server?' K=5"
	@echo "  make search-dataset DATASET=data/datasets/UnansweredQuestions/dataset_docs_public.json"
	@echo "  make serve PORT=8000"

# --------------------------------------------------------------------------- #
#  Image lifecycle                                                             #
# --------------------------------------------------------------------------- #
docker-build: ## Build (or rebuild) the CPU Docker image
	@mkdir -p "$(HF_CACHE)" "$(UV_CACHE)"
	DOCKER_BUILDKIT=1 $(DOCKER) build \
		$(DOCKER_BUILD_ARGS) \
		--build-arg USER_UID=$(IMAGE_UID) \
		--build-arg USER_GID=$(IMAGE_GID) \
		-t "$(IMAGE)" .

image: ## Internal: build the image only if it is missing
	@$(DOCKER) image inspect "$(IMAGE)" >/dev/null 2>&1 \
		|| $(MAKE) --no-print-directory docker-build

docker-clean: ## Remove the project container and image
	-@$(DOCKER) rm -f "$(CONTAINER)" >/dev/null 2>&1 || true
	-@$(DOCKER) rmi -f "$(IMAGE)" >/dev/null 2>&1 || true

rebuild: docker-clean docker-build ## Remove the image and build it again

# --------------------------------------------------------------------------- #
#  Mandatory rules (Chapter V.2)                                               #
# --------------------------------------------------------------------------- #
install: docker-build ## Build the image and install deps with uv inside it
	@echo "Dependencies installed in $(IMAGE)."
	@echo "Next: make setup-data"

run: image ## Run the CLI in Docker: make run ARGS="search \"LoRA\" --k 5"
	$(DOCKER_RUN) $(APP) $(ARGS)

debug: image ## Run the CLI under pdb in Docker: make debug ARGS="search ..."
	$(DOCKER_RUN_TTY) uv run --no-sync --frozen python -m pdb -m src $(ARGS)

clean: image ## Remove caches and temporary artifacts (inside the container)
	$(DOCKER_RUN) bash -c 'set -euo pipefail; \
		find . -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true; \
		find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true; \
		rm -rf .mypy_cache .pytest_cache .ruff_cache .coverage htmlcov \
			build dist ./*.egg-info 2>/dev/null || true'
	@echo "Caches cleaned."

lint: image ## flake8 + mypy with the mandatory flags (in Docker)
	$(DOCKER_RUN) bash -c 'flake8 src tests && mypy src tests $(MYPY_FLAGS)'

lint-strict: image ## flake8 + mypy --strict (in Docker)
	$(DOCKER_RUN) bash -c 'flake8 src tests && mypy src tests --strict'

# --------------------------------------------------------------------------- #
#  Lock / data / models                                                        #
# --------------------------------------------------------------------------- #
lock: image ## Regenerate uv.lock inside the container
	$(DOCKER_RUN) uv lock
	@echo "uv.lock updated. Run 'make rebuild' to refresh the image."

setup-data: image ## Populate data/ from tools/ (idempotent, in Docker)
	$(DOCKER_RUN) bash -c 'set -euo pipefail; \
		mkdir -p data/raw \
			data/datasets/AnsweredQuestions \
			data/datasets/UnansweredQuestions \
			data/processed \
			data/output/search_results \
			data/output/search_results_and_answer; \
		if [ ! -d data/raw/vllm-0.10.1 ]; then \
			echo "Copying corpus to data/raw/vllm-0.10.1 ..."; \
			cp -a tools/vllm-0.10.1 data/raw/; \
		fi; \
		if [ -d tools/datasets_public/public/AnsweredQuestions ]; then \
			cp -a tools/datasets_public/public/AnsweredQuestions/. \
				data/datasets/AnsweredQuestions/; \
		fi; \
		if [ -d tools/datasets_public/public/UnansweredQuestions ]; then \
			cp -a tools/datasets_public/public/UnansweredQuestions/. \
				data/datasets/UnansweredQuestions/; \
		fi'
	@echo "Data layout ready:"
	@echo "  corpus:   data/raw/vllm-0.10.1"
	@echo "  datasets: data/datasets/{Answered,Unanswered}Questions"

model-warmup: image ## Download/cache Qwen3-0.6B and MiniLM into HF_CACHE
	$(DOCKER_RUN) python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; \
AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B'); \
AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B', dtype='auto'); \
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('all-MiniLM-L6-v2'); \
print('Models cached in /cache/huggingface')"

# --------------------------------------------------------------------------- #
#  Index / search / answer / evaluate                                          #
# --------------------------------------------------------------------------- #
index: image ## Build the index: make index MAX_CHUNK_SIZE=1200 [INDEX_ARGS=--incremental]
	$(DOCKER_RUN) $(APP) index \
		--max_chunk_size $(MAX_CHUNK_SIZE) $(INDEX_ARGS)

stats: image ## Inspect the index: files, chunks, avgdl, BM25 parameters
	$(DOCKER_RUN) $(APP) stats $(STATS_ARGS)

show-chunk: image ## Show a chunk: make show-chunk CHUNK_ARGS="--chunk_id ID"
	$(DOCKER_RUN) $(APP) show_chunk $(CHUNK_ARGS)

inspect-chunks: image ## Preview chunking/BM25: make inspect-chunks CHUNK_ARGS="--path FILE --query Q"
	$(DOCKER_RUN) $(APP) inspect_chunks $(CHUNK_ARGS)

search: image ## Single query: make search Q="..." K=5
	@if [ -z "$(strip $(Q))" ]; then \
		echo "usage: make search Q='your question' [K=5]" >&2; exit 2; \
	fi
	$(DOCKER_RUN) $(APP) search "$(Q)" --k $(K) $(SEARCH_ARGS)

search-dataset: image ## Batch search: make search-dataset DATASET=... K=10 SCOPE=...
	$(DOCKER_RUN) $(APP) search_dataset \
		--dataset_path "$(DATASET)" \
		--k $(K) \
		--save_directory "data/output/search_results/$(SCOPE)"

search-docs: image ## Search the public docs dataset
	$(MAKE) --no-print-directory search-dataset \
		DATASET=data/datasets/UnansweredQuestions/dataset_docs_public.json \
		SCOPE=UnansweredQuestions

search-code: image ## Search the public code dataset
	$(MAKE) --no-print-directory search-dataset \
		DATASET=data/datasets/UnansweredQuestions/dataset_code_public.json \
		SCOPE=UnansweredQuestions

answer: image ## Single answer: make answer Q="..." K=5
	@if [ -z "$(strip $(Q))" ]; then \
		echo "usage: make answer Q='your question' [K=5]" >&2; exit 2; \
	fi
	$(DOCKER_RUN) $(APP) answer "$(Q)" --k $(K)

answer-dataset: image ## Generate answers: make answer-dataset SR=... SCOPE=...
	$(DOCKER_RUN) $(APP) answer_dataset \
		--student_search_results_path "$(SR)" \
		--save_directory "data/output/search_results_and_answer/$(SCOPE)"

evaluate: image ## Local recall@k: make evaluate SR=... GT=...
	$(DOCKER_RUN) $(APP) evaluate \
		--student_search_results_path "$(SR)" \
		--dataset_path "$(GT)" \
		--k $(K)

serve: image ## Bonus 5: local HTTP API on BIND:PORT (loopback by default)
	$(DOCKER) run --rm --init \
		--name "$(CONTAINER)" \
		-p "$(BIND):$(PORT):8000" \
		-e PYTHONDONTWRITEBYTECODE=1 \
		-e PYTHONUNBUFFERED=1 \
		-e HF_HOME=/cache/huggingface \
		-e HF_HUB_DISABLE_TELEMETRY=1 \
		-e TOKENIZERS_PARALLELISM=false \
		-v "$(CURDIR):/app:z" \
		-v "$(HF_CACHE):/cache/huggingface:z" \
		-v "$(UV_CACHE):/cache/uv:z" \
		-w /app \
		$(IMAGE) \
		$(APP) serve --host 0.0.0.0 --port 8000

stop: ## Stop the local HTTP API container
	-@$(DOCKER) rm -f "$(CONTAINER)" >/dev/null 2>&1 || true

# --------------------------------------------------------------------------- #
#  Docker Compose (optional, bonus 5)                                          #
# --------------------------------------------------------------------------- #
compose-up: image ## Start the HTTP API with Compose (loopback by default)
	@mkdir -p data/processed "$(HF_CACHE)" "$(UV_CACHE)"
	HOST_UID=$(IMAGE_UID) HOST_GID=$(IMAGE_GID) \
		HF_CACHE="$(HF_CACHE)" UV_CACHE="$(UV_CACHE)" \
		BIND="$(BIND)" PORT="$(PORT)" \
		$(DOCKER) compose up -d api

compose-down: ## Stop and remove the Compose services
	$(DOCKER) compose down

compose-logs: ## Follow the Compose API logs
	$(DOCKER) compose logs -f api

compose-index: image ## Build the index through the Compose one-shot service
	@mkdir -p data/processed "$(HF_CACHE)" "$(UV_CACHE)"
	HOST_UID=$(IMAGE_UID) HOST_GID=$(IMAGE_GID) \
		HF_CACHE="$(HF_CACHE)" UV_CACHE="$(UV_CACHE)" \
		MAX_CHUNK_SIZE="$(MAX_CHUNK_SIZE)" \
		$(DOCKER) compose --profile tools run --rm indexer

compose-config: ## Validate and print the resolved Compose configuration
	$(DOCKER) compose --profile tools config

pipeline: image ## setup-data + index + search both public datasets
	$(MAKE) --no-print-directory setup-data
	$(MAKE) --no-print-directory index
	$(MAKE) --no-print-directory search-docs
	$(MAKE) --no-print-directory search-code
	@echo "Pipeline search outputs:"
	@$(DOCKER_RUN) find data/output/search_results -name "*.json" -print

# --------------------------------------------------------------------------- #
#  Tests                                                                       #
# --------------------------------------------------------------------------- #
test: image ## Run the full test suite in Docker
	$(DOCKER_RUN) uv run --no-sync --frozen pytest

test-live: image ## Run the full suite with live progress: make test-live ARGS="-k bm25"
	$(DOCKER_RUN_TTY) python tests/run_tests.py --engine local --color always $(ARGS)

test-fast: image ## Run tests except slow ones in Docker
	$(DOCKER_RUN) uv run --no-sync --frozen pytest -m "not slow"

test-index: image ## Run only the Phase 1 (chunking + indexing) tests
	$(DOCKER_RUN) bash -c 'pytest \
		tests/test_offsets.py \
		tests/test_io.py \
		tests/test_walker.py \
		tests/test_chunk.py \
		tests/test_python_chunker.py \
		tests/test_markdown_chunker.py \
		tests/test_text_chunker.py \
		tests/test_tokenizer.py \
		tests/test_bm25.py \
		tests/test_corpus.py \
		tests/test_store.py \
		tests/test_indexer.py; \
		rc=$$?; if [ $$rc -eq 5 ]; then \
			echo "No Phase 1 tests implemented yet."; exit 0; \
		fi; exit $$rc'

test-bonus: image ## Run only the bonus tests (pytest marker: bonus)
	$(DOCKER_RUN) bash -c 'pytest -m bonus; \
		rc=$$?; if [ $$rc -eq 5 ]; then \
			echo "No bonus tests implemented yet."; exit 0; \
		fi; exit $$rc'

coverage: image ## Run tests with coverage in Docker
	$(DOCKER_RUN) uv run --no-sync --frozen pytest --cov=src \
		--cov-report=term-missing

# --------------------------------------------------------------------------- #
#  Interactive helpers                                                        #
# --------------------------------------------------------------------------- #
shell: image ## Open a bash shell inside the container
	@mkdir -p "$(HF_CACHE)" "$(UV_CACHE)"
	$(DOCKER) run -it $(DOCKER_RUN_FLAGS) --entrypoint /bin/bash $(IMAGE)

# Compatibility aliases kept for the README and muscle memory.
docker-run: run ## Alias for run
docker-debug: debug ## Alias for debug
docker-shell: shell ## Alias for shell
docker-lint: lint ## Alias for lint
docker-test: test ## Alias for test

# --------------------------------------------------------------------------- #
#  Destructive cleanup                                                        #
# --------------------------------------------------------------------------- #
fclean: image ## clean + remove index, outputs and the Docker image
	$(DOCKER_RUN) bash -c 'set -euo pipefail; \
		find . -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true; \
		find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true; \
		rm -rf .mypy_cache .pytest_cache .ruff_cache .coverage htmlcov \
			build dist ./*.egg-info data/processed data/output 2>/dev/null || true'
	@$(DOCKER) rmi -f "$(IMAGE)" >/dev/null 2>&1 || true
	@echo "Caches, index, outputs and image removed."
	@echo "data/raw and data/datasets were kept on purpose."
	@echo "Remove $(HF_CACHE) manually only if you want to re-download models."

.PHONY: help docker-build image docker-clean rebuild install run debug clean \
	lint lint-strict lock setup-data model-warmup index stats show-chunk \
	inspect-chunks search search-dataset search-docs search-code answer \
	answer-dataset evaluate serve stop pipeline compose-up compose-down \
	compose-logs compose-index compose-config test test-live test-fast test-index \
	test-bonus coverage shell docker-run docker-debug docker-shell \
	docker-lint docker-test fclean

