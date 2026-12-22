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

# --------------------------------------------------------------------------- #
#  Container settings                                                          #
# --------------------------------------------------------------------------- #
DOCKER           ?= docker
IMAGE            ?= rag-against-the-machine:latest
CONTAINER        ?= rag-against-the-machine
DOCKER_BUILD_ARGS ?=

# Host UID/GID are baked into the image so files created in the bind mount
# (index, outputs, caches) are owned by the developer, not by root.
HOST_UID := $(shell id -u)
HOST_GID := $(shell id -g)

# Rootless Docker maps the container's root user to the host developer, so the
# image must run as root there (arbitrary host UIDs are not mappable and would
# make chown fail with EINVAL). A rootful daemon uses the host UID/GID instead.
DOCKER_ROOTLESS := $(shell $(DOCKER) info --format '{{json .SecurityOptions}}' \
	2>/dev/null | grep -q rootless && echo 1)
ifeq ($(DOCKER_ROOTLESS),1)
IMAGE_UID := 0
IMAGE_GID := 0
else
IMAGE_UID := $(HOST_UID)
IMAGE_GID := $(HOST_GID)
endif

# Persistent caches live on the host and are mounted into the container.
# Override them when the home partition is small:
#   make index HF_CACHE=/mnt/big/rag-hf
HF_CACHE ?= $(HOME)/.cache/huggingface
UV_CACHE ?= $(HOME)/.cache/uv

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
SERVE_RUN      = $(DOCKER) run $(DOCKER_RUN_FLAGS) \
	--name "$(CONTAINER)" -p "$(BIND):$(PORT):8000"

# Inside the image the environment is already synced at build time, so there
# is no need (and no right) to sync again at runtime.
APP = uv run --no-sync --frozen python -m src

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

# Model selection for cache warmup. Comma-separated lists cache several models
# of each kind in one container run. MODEL is a shortcut for a single LLM.
LLM_MODELS       ?= Qwen/Qwen3-0.6B
EMBEDDING_MODELS ?= all-MiniLM-L6-v2
MODEL            ?=
ifneq ($(strip $(MODEL)),)
LLM_MODELS       := $(MODEL)
EMBEDDING_MODELS :=
endif

# Curated presets printed by `make model-list` (copy/paste into LLM_MODELS).
QWEN_06B  ?= Qwen/Qwen3-0.6B
QWEN_17B  ?= Qwen/Qwen3-1.7B
QWEN_4B   ?= Qwen/Qwen3-4B
MINILM    ?= all-MiniLM-L6-v2
MPNET     ?= all-mpnet-base-v2
BGE_SMALL ?= BAAI/bge-small-en-v1.5

QUERY ?= Qwen3
LIMIT ?= 10

ARGS           ?=
TEST_ARGS      ?=
INDEX_ARGS     ?=
SEARCH_ARGS    ?=
STATS_ARGS     ?=
CHUNK_ARGS     ?=
INGEST_SOURCE  ?=
INGEST_DERIVED ?= data/derived
TABLE_MODE     ?= markdown

# Mypy flags mandated by rag.md Chapter V.2.
MYPY_FLAGS = --warn-return-any \
	--warn-unused-ignores \
	--ignore-missing-imports \
	--disallow-untyped-defs \
	--check-untyped-defs

# --------------------------------------------------------------------------- #
#  Pretty, deterministic output                                                #
# --------------------------------------------------------------------------- #
# `Q` is the single-query argument (`make search Q="..." K=5`), so the prefix
# that hides raw commands is called AT. Pass V=1 to echo every command.
ifeq ($(V),1)
AT :=
else
AT := @
endif

BLUE   := \033[1;34m
GREEN  := \033[1;32m
YELLOW := \033[1;33m
RED    := \033[1;31m
RESET  := \033[0m

STEP = @printf '$(BLUE)==>$(RESET) %s\n' "$(1)"
OK   = @printf '$(GREEN)  ok$(RESET) %s\n' "$(1)"
NOTE = @printf '$(YELLOW) note$(RESET) %s\n' "$(1)"

help: ## Show this help
	@printf '$(BLUE)RAG against the machine$(RESET) - container-only targets\n\n'
	@printf 'Usage: $(YELLOW)make <target>$(RESET) [VAR=value ...]\n\n'
	@grep -E '^[a-zA-Z0-9_.-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1;33m%-18s\033[0m %s\n", $$1, $$2}' \
		|| true
	@printf '\nExamples:\n'
	@printf '  $(YELLOW)%-18s$(RESET) %s\n' 'make install' 'Build the image and install dependencies'
	@printf '  $(YELLOW)%-18s$(RESET) %s\n' 'make setup-data' 'Populate data/ from tools/'
	@printf '  $(YELLOW)%-18s$(RESET) %s\n' 'make index' 'Index the corpus inside Docker'
	@printf '  $(YELLOW)%-18s$(RESET) %s\n' 'make model-list' 'Show model presets; make model-search QUERY="Qwen3"'
	@printf '  $(YELLOW)%-18s$(RESET) %s\n' 'make rm' 'Clear $(HF_CACHE) and re-download the selected models'
	@printf '  $(YELLOW)%-18s$(RESET) %s\n' 'make search' 'Q="How to configure the OpenAI server?" K=5'
	@printf '  $(YELLOW)%-18s$(RESET) %s\n' 'make search-dataset' 'DATASET=... K=10 SCOPE=UnansweredQuestions'
	@printf '  $(YELLOW)%-18s$(RESET) %s\n' 'make serve' 'Start the optional local HTTP API'
	@printf '  $(YELLOW)%-18s$(RESET) %s\n' 'make test' 'TEST_ARGS="-k retrieval" for a colourful, filtered suite'
	@printf '\nSet V=1 to echo the raw commands.\n'

# --------------------------------------------------------------------------- #
#  Image lifecycle                                                             #
# --------------------------------------------------------------------------- #
docker-build: ## Build (or rebuild) the CPU Docker image
	$(call STEP,Building image $(IMAGE))
	$(AT)mkdir -p "$(HF_CACHE)" "$(UV_CACHE)"
	$(AT)DOCKER_BUILDKIT=1 $(DOCKER) build \
		$(DOCKER_BUILD_ARGS) \
		--build-arg USER_UID=$(IMAGE_UID) \
		--build-arg USER_GID=$(IMAGE_GID) \
		-t "$(IMAGE)" .
	$(call OK,Image $(IMAGE) ready)

image: ## Internal: build the image only if it is missing
	$(AT)$(DOCKER) image inspect "$(IMAGE)" >/dev/null 2>&1 \
		|| $(MAKE) --no-print-directory docker-build

docker-clean: ## Remove the project container and image
	$(call STEP,Removing container and image)
	-$(AT)$(DOCKER) rm -f "$(CONTAINER)" >/dev/null 2>&1 || true
	-$(AT)$(DOCKER) rmi -f "$(IMAGE)" >/dev/null 2>&1 || true
	$(call OK,Container and image removed)

rebuild: docker-clean docker-build ## Remove the image and build it again

# --------------------------------------------------------------------------- #
#  Mandatory rules (Chapter V.2)                                               #
# --------------------------------------------------------------------------- #
install: docker-build ## Build the image and install deps with uv inside it
	$(call OK,Dependencies installed in $(IMAGE))
	$(call NOTE,Run make setup-data to populate data/)

run: image ## Run the CLI in Docker: make run ARGS="search \"LoRA\" --k 5"
	$(call STEP,Launching CLI in Docker)
	$(AT)$(DOCKER_RUN) $(APP) $(ARGS)

debug: image ## Run the CLI under pdb in Docker: make debug ARGS="search ..."
	$(call STEP,Starting pdb in Docker)
	$(AT)$(DOCKER_RUN_TTY) uv run --no-sync --frozen python -m pdb -m src $(ARGS)

clean: image ## Remove caches and temporary artifacts inside the container
	$(call STEP,Removing Python caches inside the container)
	$(AT)$(DOCKER_RUN) bash -c 'set -euo pipefail; \
		find . -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true; \
		find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true; \
		rm -rf .mypy_cache .pytest_cache .ruff_cache .coverage htmlcov \
			build dist ./*.egg-info 2>/dev/null || true'
	$(call OK,Caches cleaned)

lint: image ## flake8 + mypy with the mandatory flags in Docker
	$(call STEP,Running flake8)
	$(AT)$(DOCKER_RUN) bash -c 'flake8 src tests'
	$(call OK,flake8 clean)
	$(call STEP,Running mypy)
	$(AT)$(DOCKER_RUN) bash -c 'mypy src tests $(MYPY_FLAGS)'
	$(call OK,mypy clean)

lint-strict: image ## flake8 + mypy --strict in Docker
	$(call STEP,Running flake8)
	$(AT)$(DOCKER_RUN) bash -c 'flake8 src tests'
	$(call OK,flake8 clean)
	$(call STEP,Running mypy --strict)
	$(AT)$(DOCKER_RUN) bash -c 'mypy src tests --strict'
	$(call OK,mypy --strict clean)

# --------------------------------------------------------------------------- #
#  Lock / data / models                                                        #
# --------------------------------------------------------------------------- #
lock: image ## Regenerate uv.lock inside the container
	$(call STEP,Regenerating uv.lock)
	$(AT)$(DOCKER_RUN) uv lock
	$(call OK,uv.lock updated)
	$(call NOTE,Run make rebuild to refresh the image)

setup-data: image ## Populate data/ from tools/ (idempotent, in Docker)
	$(call STEP,Preparing data/ layout)
	$(AT)$(DOCKER_RUN) bash -c 'set -euo pipefail; \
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
	$(call OK,Data layout ready)
	$(call NOTE,Corpus at data/raw/vllm-0.10.1)
	$(call NOTE,Datasets under data/datasets/AnsweredQuestions and UnansweredQuestions)

model-warmup: image ## Cache models in HF_CACHE: make model-warmup LLM_MODELS="a,b" EMBEDDING_MODELS="c"
	$(call STEP,Checking model selection)
	$(AT)if [ -z "$(strip $(LLM_MODELS)$(EMBEDDING_MODELS))" ]; then \
		printf '$(RED)usage:$(RESET) make model-warmup LLM_MODELS="..." [EMBEDDING_MODELS="..."]\n' >&2; exit 2; \
	fi
	$(call STEP,Caching LLMs: $(LLM_MODELS))
	$(call STEP,Caching embeddings: $(EMBEDDING_MODELS))
	$(AT)$(DOCKER_RUN) python -c 'import sys; \
		from transformers import AutoTokenizer, AutoModelForCausalLM; \
		from sentence_transformers import SentenceTransformer; \
		llms = [m for m in sys.argv[1].split(",") if m]; \
		embs = [m for m in sys.argv[2].split(",") if m]; \
		[(AutoTokenizer.from_pretrained(m), AutoModelForCausalLM.from_pretrained(m, dtype="auto")) for m in llms]; \
		[SentenceTransformer(m) for m in embs]; \
		print("cached", len(llms), "LLM and", len(embs), "embedding model(s)")' \
		"$(LLM_MODELS)" "$(EMBEDDING_MODELS)"
	$(call OK,Models cached in $(HF_CACHE))

models-clean: ## Remove only the Hugging Face cache: make models-clean HF_CACHE=...
	$(call STEP,Checking HF_CACHE path)
	$(AT)case "$(HF_CACHE)" in ""|"/"|"$$HOME") \
		printf '$(RED)refusing:$(RESET) unsafe HF_CACHE=$(HF_CACHE)\n' >&2; exit 2;; \
	esac
	$(call STEP,Removing $(HF_CACHE))
	$(AT)rm -rf "$(HF_CACHE)"
	$(AT)mkdir -p "$(HF_CACHE)"
	$(call OK,Hugging Face cache removed)

model-reset: ## Delete HF_CACHE and re-download the selected models (alias: rm)
	$(call NOTE,This deletes $(HF_CACHE); stop make serve first if it is running)
	$(AT)$(MAKE) --no-print-directory models-clean
	$(AT)$(MAKE) --no-print-directory model-warmup
	$(call OK,Models reinstalled)

rm: model-reset ## Alias for model-reset

model-list: ## Show curated model ids for LLM_MODELS / EMBEDDING_MODELS
	$(call STEP,Available model presets)
	@printf '  $(YELLOW)%-14s$(RESET) %-38s %s\n' 'LLM' '$(QWEN_06B)' 'mandatory default: Qwen3-0.6B'
	@printf '  $(YELLOW)%-14s$(RESET) %-38s %s\n' 'LLM' '$(QWEN_17B)' 'optional, larger CPU model'
	@printf '  $(YELLOW)%-14s$(RESET) %-38s %s\n' 'LLM' '$(QWEN_4B)' 'optional, needs more RAM'
	@printf '  $(YELLOW)%-14s$(RESET) %-38s %s\n' 'embed' '$(MINILM)' 'bonus 1/2 default'
	@printf '  $(YELLOW)%-14s$(RESET) %-38s %s\n' 'embed' '$(MPNET)' 'optional, better quality'
	@printf '  $(YELLOW)%-14s$(RESET) %-38s %s\n' 'embed' '$(BGE_SMALL)' 'optional, small multilingual'
	@printf '\nUse: make model-warmup LLM_MODELS="$(QWEN_17B)" EMBEDDING_MODELS="$(MPNET)"\n'
	@printf 'Or:  make model-warmup MODEL="$(QWEN_06B)"  (LLM only)\n'
	@printf 'Or:  make model-search QUERY="Qwen3" LIMIT=10 to query the Hub.\n'

model-search: image ## Search Hugging Face Hub: make model-search QUERY="Qwen3" LIMIT=10
	$(AT)if [ -z "$(strip $(QUERY))" ]; then \
		printf '$(RED)usage:$(RESET) make model-search QUERY="Qwen3" [LIMIT=10]\n' >&2; exit 2; \
	fi
	$(call STEP,Searching Hub for $(QUERY))
	$(AT)if ! $(DOCKER_RUN) python -c 'from huggingface_hub import HfApi; \
		[print(f"{m.id:<55} downloads={m.downloads}") for m in \
		HfApi().list_models(search="$(QUERY)", limit=$(LIMIT), sort="downloads", direction=-1)]'; \
	then \
		printf '$(YELLOW) note$(RESET) Hub search failed (offline?); use make model-list instead.\n'; \
	fi
	$(call OK,Hub search finished)

# --------------------------------------------------------------------------- #
#  Index / search / answer / evaluate                                          #
# --------------------------------------------------------------------------- #
index: image ## Build the index: make index MAX_CHUNK_SIZE=1200 [INDEX_ARGS=--incremental]
	$(call STEP,Building index with max_chunk_size=$(MAX_CHUNK_SIZE))
	$(AT)$(DOCKER_RUN) $(APP) index \
		--max_chunk_size $(MAX_CHUNK_SIZE) $(INDEX_ARGS)
	$(call OK,Index written to data/processed)

stats: image ## Inspect the index: files, chunks, avgdl, BM25 parameters
	$(call STEP,Reading index manifest and statistics)
	$(AT)$(DOCKER_RUN) $(APP) stats $(STATS_ARGS)

show-chunk: image ## Show a chunk: make show-chunk CHUNK_ARGS="--chunk_id ID"
	$(call STEP,Reading stored chunk)
	$(AT)$(DOCKER_RUN) $(APP) show_chunk $(CHUNK_ARGS)

inspect-chunks: image ## Preview chunking and BM25 without persisting
	$(call STEP,Building in-memory preview)
	$(AT)$(DOCKER_RUN) $(APP) inspect_chunks $(CHUNK_ARGS)

ingest-pdf: image ## Convert PDFs to derived Markdown: make ingest-pdf INGEST_SOURCE=... [TABLE_MODE=markdown]
	$(AT)if [ -z "$(strip $(INGEST_SOURCE))" ]; then \
		printf '$(RED)usage:$(RESET) make ingest-pdf INGEST_SOURCE=<pdf|dir> [INGEST_DERIVED=data/derived] [TABLE_MODE=markdown]\n' >&2; exit 2; \
	fi
	$(call STEP,Converting PDFs to Markdown)
	$(AT)$(DOCKER_RUN) $(APP) ingest_pdf "$(INGEST_SOURCE)" "$(INGEST_DERIVED)" \
		--table_mode "$(TABLE_MODE)"
	$(call OK,Derived Markdown under $(INGEST_DERIVED))

ingest-html: image ## Extract main HTML content: make ingest-html INGEST_SOURCE=...
	$(AT)if [ -z "$(strip $(INGEST_SOURCE))" ]; then \
		printf '$(RED)usage:$(RESET) make ingest-html INGEST_SOURCE=<html|dir> [INGEST_DERIVED=data/derived]\n' >&2; exit 2; \
	fi
	$(call STEP,Extracting HTML main content)
	$(AT)$(DOCKER_RUN) $(APP) ingest_html "$(INGEST_SOURCE)" "$(INGEST_DERIVED)"
	$(call OK,Derived Markdown under $(INGEST_DERIVED))

search: image ## Single query: make search Q="..." K=5
	$(AT)if [ -z "$(strip $(Q))" ]; then \
		printf '$(RED)usage:$(RESET) make search Q="your question" [K=5]\n' >&2; exit 2; \
	fi
	$(call STEP,Searching in Docker)
	$(AT)$(DOCKER_RUN) $(APP) search "$(Q)" --k $(K) $(SEARCH_ARGS)

search-dataset: image ## Batch search: make search-dataset DATASET=... K=10 SCOPE=...
	$(call STEP,Searching dataset $(notdir $(DATASET)))
	$(AT)$(DOCKER_RUN) $(APP) search_dataset \
		--dataset_path "$(DATASET)" \
		--k $(K) \
		--save_directory "data/output/search_results/$(SCOPE)"
	$(call OK,Results under data/output/search_results/$(SCOPE))

search-docs: image ## Search the public docs dataset
	$(AT)$(MAKE) --no-print-directory search-dataset \
		DATASET=data/datasets/UnansweredQuestions/dataset_docs_public.json \
		SCOPE=UnansweredQuestions

search-code: image ## Search the public code dataset
	$(AT)$(MAKE) --no-print-directory search-dataset \
		DATASET=data/datasets/UnansweredQuestions/dataset_code_public.json \
		SCOPE=UnansweredQuestions

answer: image ## Single answer: make answer Q="..." K=5
	$(AT)if [ -z "$(strip $(Q))" ]; then \
		printf '$(RED)usage:$(RESET) make answer Q="your question" [K=5]\n' >&2; exit 2; \
	fi
	$(call STEP,Generating answer in Docker)
	$(AT)$(DOCKER_RUN) $(APP) answer "$(Q)" --k $(K)

answer-dataset: image ## Generate answers: make answer-dataset SR=... SCOPE=...
	$(call STEP,Generating answers for $(notdir $(SR)))
	$(AT)$(DOCKER_RUN) $(APP) answer_dataset \
		--student_search_results_path "$(SR)" \
		--save_directory "data/output/search_results_and_answer/$(SCOPE)"
	$(call OK,Answers under data/output/search_results_and_answer/$(SCOPE))

evaluate: image ## Local recall@k: make evaluate SR=... GT=...
	$(call STEP,Evaluating recall@k)
	$(AT)$(DOCKER_RUN) $(APP) evaluate \
		--student_search_results_path "$(SR)" \
		--dataset_path "$(GT)" \
		--k $(K)

serve: image ## Bonus 5: local HTTP API on BIND:PORT (loopback by default)
	$(call STEP,Starting API on $(BIND):$(PORT))
	$(AT)$(SERVE_RUN) $(IMAGE) \
		$(APP) serve --host 0.0.0.0 --port 8000

stop: ## Stop the local HTTP API container
	$(call STEP,Stopping local API)
	-$(AT)$(DOCKER) rm -f "$(CONTAINER)" >/dev/null 2>&1 || true
	$(call OK,API stopped)

# --------------------------------------------------------------------------- #
#  Docker Compose (optional, bonus 5)                                          #
# --------------------------------------------------------------------------- #
compose-up: image ## Start the HTTP API with Compose (loopback by default)
	$(call STEP,Starting Compose API on $(BIND):$(PORT))
	$(AT)mkdir -p data/processed "$(HF_CACHE)" "$(UV_CACHE)"
	$(AT)HOST_UID=$(IMAGE_UID) HOST_GID=$(IMAGE_GID) \
		HF_CACHE="$(HF_CACHE)" UV_CACHE="$(UV_CACHE)" \
		BIND="$(BIND)" PORT="$(PORT)" \
		$(DOCKER) compose up -d api
	$(call OK,Compose API started)

compose-down: ## Stop and remove the Compose services
	$(call STEP,Stopping Compose services)
	$(AT)$(DOCKER) compose down
	$(call OK,Compose services stopped)

compose-logs: ## Follow the Compose API logs
	$(call STEP,Following Compose API logs)
	$(AT)$(DOCKER) compose logs -f api

compose-index: image ## Build the index through the Compose one-shot service
	$(call STEP,Indexing through Compose)
	$(AT)mkdir -p data/processed "$(HF_CACHE)" "$(UV_CACHE)"
	$(AT)HOST_UID=$(IMAGE_UID) HOST_GID=$(IMAGE_GID) \
		HF_CACHE="$(HF_CACHE)" UV_CACHE="$(UV_CACHE)" \
		MAX_CHUNK_SIZE="$(MAX_CHUNK_SIZE)" \
		$(DOCKER) compose --profile tools run --rm indexer
	$(call OK,Compose index finished)

compose-config: ## Validate and print the resolved Compose configuration
	$(call STEP,Resolving Compose configuration)
	$(AT)$(DOCKER) compose --profile tools config

pipeline: image ## setup-data + index + search both public datasets
	$(call STEP,Running full search pipeline)
	$(AT)$(MAKE) --no-print-directory setup-data
	$(AT)$(MAKE) --no-print-directory index
	$(AT)$(MAKE) --no-print-directory search-docs
	$(AT)$(MAKE) --no-print-directory search-code
	$(AT)$(DOCKER_RUN) find data/output/search_results -name "*.json" -print
	$(call OK,Search outputs written)

# --------------------------------------------------------------------------- #
#  Tests                                                                       #
# --------------------------------------------------------------------------- #
test: image ## Run the full suite with live progress: make test TEST_ARGS="-k retrieval"
	$(call STEP,Running full test suite with live progress)
	$(AT)$(DOCKER_RUN) python tests/run_tests.py --engine local --color always $(TEST_ARGS)
	$(call OK,Test suite passed)

test-live: image ## Same suite with a TTY: make test-live ARGS="-k bm25"
	$(call STEP,Running pytest with live progress)
	$(AT)$(DOCKER_RUN_TTY) python tests/run_tests.py --engine local --color always $(ARGS)
	$(call OK,Test suite passed)

test-fast: image ## Run tests except slow ones in Docker
	$(call STEP,Running fast test suite with live progress)
	$(AT)$(DOCKER_RUN) python tests/run_tests.py --engine local --color always -m "not slow" $(TEST_ARGS)
	$(call OK,Fast suite passed)

test-index: image ## Run only the Phase 1 (chunking + indexing) tests
	$(call STEP,Running Phase 1 tests)
	$(AT)$(DOCKER_RUN) bash -c 'pytest \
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
	$(call OK,Phase 1 tests passed)

test-bonus: image ## Run only the bonus tests (pytest marker: bonus)
	$(call STEP,Running bonus tests)
	$(AT)$(DOCKER_RUN) bash -c 'pytest -m bonus; \
		rc=$$?; if [ $$rc -eq 5 ]; then \
			echo "No bonus tests implemented yet."; exit 0; \
		fi; exit $$rc'
	$(call OK,Bonus tests passed)

coverage: image ## Run tests with coverage in Docker
	$(call STEP,Running pytest with coverage)
	$(AT)$(DOCKER_RUN) uv run --no-sync --frozen pytest --cov=src \
		--cov-report=term-missing
	$(call OK,Coverage report written)

# --------------------------------------------------------------------------- #
#  Interactive helpers                                                        #
# --------------------------------------------------------------------------- #
shell: image ## Open a bash shell inside the container
	$(call STEP,Opening shell in Docker)
	$(AT)mkdir -p "$(HF_CACHE)" "$(UV_CACHE)"
	$(AT)$(DOCKER) run -it $(DOCKER_RUN_FLAGS) --entrypoint /bin/bash $(IMAGE)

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
	$(call STEP,Removing caches, index and outputs)
	$(AT)$(DOCKER_RUN) bash -c 'set -euo pipefail; \
		find . -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true; \
		find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true; \
		rm -rf .mypy_cache .pytest_cache .ruff_cache .coverage htmlcov \
			build dist ./*.egg-info data/processed data/output 2>/dev/null || true'
	$(call STEP,Removing Docker image)
	-$(AT)$(DOCKER) rmi -f "$(IMAGE)" >/dev/null 2>&1 || true
	$(call OK,Caches / index / outputs / image removed)
	$(call NOTE,data/raw and data/datasets were kept on purpose)
	$(call NOTE,Run make rm to delete $(HF_CACHE) and re-download models)

.PHONY: help docker-build image docker-clean rebuild install run debug clean \
	lint lint-strict lock setup-data model-warmup models-clean model-reset \
	rm model-list model-search index stats show-chunk \
	inspect-chunks search search-dataset search-docs search-code answer \
	answer-dataset evaluate serve stop pipeline compose-up compose-down \
	compose-logs compose-index compose-config test test-live test-fast test-index \
	test-bonus coverage shell docker-run docker-debug docker-shell \
	docker-lint docker-test fclean
