# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# RAG against the machine - CPU-only image
#
# The Makefile builds this image with USER_UID/USER_GID matching the host
# developer, so every file written to the bind-mounted repository is owned by
# the right user. Nothing is executed on the host directly.
#
# Build (normally through make install):
#   docker build --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) \
#     -t rag-against-the-machine .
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

# libgomp1 is required by the PyTorch CPU wheels; findutils powers `make clean`
# from inside the container; curl helps with the bonus HTTP API healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        findutils \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /bin/

WORKDIR /app

# Dependency layer: only invalidated when pyproject.toml or uv.lock changes.
# --no-install-project keeps this layer independent from src/.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/cache/uv,sharing=locked \
    uv sync --frozen --all-groups --no-install-project

# The application user is created after the dependency layer so changing the
# host UID/GID does not invalidate the expensive torch download.
ARG USERNAME=appuser
ARG USER_UID=1000
ARG USER_GID=1000

RUN groupadd --gid "${USER_GID}" "${USERNAME}" \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" \
        --create-home --shell /bin/bash "${USERNAME}" \
    && mkdir -p /cache/uv /cache/huggingface \
    && chown -R "${USERNAME}:${USERNAME}" /cache /opt/venv

# Application layer.
COPY . /app
RUN chown -R "${USERNAME}:${USERNAME}" /app

USER ${USERNAME}

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "--frozen", "python", "-m", "src"]
