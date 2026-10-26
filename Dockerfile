# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# RAG against the machine — CPU-only image
#
# Build:
#   docker build -t rag-against-the-machine .
# Run:
#   docker run --rm -it --user "$(id -u):$(id -g)" \
#     -e HOME=/tmp -e HF_HOME=/cache/huggingface \
#     -v "$PWD:/app" -v "$HOME/.cache/huggingface:/cache/huggingface" \
#     rag-against-the-machine --help
#
# The corpus, index, datasets and outputs are mounted at runtime; they are
# deliberately not baked into the image (see .dockerignore).
# ---------------------------------------------------------------------------

FROM ghcr.io/astral-sh/uv:0.12.21 AS uv

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_CACHE_DIR=/cache/uv \
    HF_HOME=/cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    PATH="/opt/venv/bin:$PATH"

# libgomp1 is required by the PyTorch CPU wheels; curl is useful for the
# bonus HTTP API healthcheck and for debugging inside the container.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /bin/

ARG USERNAME=appuser
ARG USER_UID=1000
ARG USER_GID=1000

RUN groupadd --gid "${USER_GID}" "${USERNAME}" \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" \
        --create-home --shell /bin/bash "${USERNAME}" \
    && mkdir -p /app /cache/uv /cache/huggingface \
    && chown -R "${USERNAME}:${USERNAME}" /app /cache \
    && chmod -R 0777 /cache

WORKDIR /app

# Dependency layer: only invalidated when pyproject.toml or uv.lock changes.
# --no-install-project keeps this layer independent from src/.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/cache/uv,sharing=locked \
    uv sync --frozen --all-groups --no-install-project \
    && chmod -R a+rX /opt/venv

# Application layer.
COPY . /app
RUN chown -R "${USERNAME}:${USERNAME}" /app

# Default runtime user. The Makefile overrides it with the host UID/GID so
# mounted outputs are owned by the developer and not by root.
USER ${USERNAME}

EXPOSE 8000

CMD ["python", "-m", "src"]
