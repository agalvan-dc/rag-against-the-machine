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
# With rootless Docker the Makefile passes 0/0 instead: container root already
# maps to the host developer, and host UIDs are not mappable inside the
# user namespace.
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
# The `pdf` extra unlocks optional PDF/table ingestion; mandatory indexing never
# imports it. --no-install-project keeps this layer independent from src/.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/cache/uv,sharing=locked \
    uv sync --frozen --all-groups --extra pdf --no-install-project

# The application user is created after the dependency layer so changing the
# host UID/GID does not invalidate the expensive torch download.
#
# Rootless Docker maps the container's root user to the host developer, so the
# Makefile passes USER_UID=0/USER_GID=0 and no user is created. With a rootful
# daemon the host UID/GID are used instead, keeping bind-mounted files owned by
# the developer. A rootless user namespace cannot map arbitrary host UIDs, and
# chown to an unmapped UID fails with EINVAL, hence the explicit check.
ARG USERNAME=appuser
ARG USER_UID=1000
ARG USER_GID=1000

RUN set -eux; \
    mkdir -p /cache/uv /cache/huggingface; \
    if [ "${USER_UID}" != "0" ]; then \
        groupadd --gid "${USER_GID}" "${USERNAME}"; \
        useradd --uid "${USER_UID}" --gid "${USER_GID}" \
            --create-home --shell /bin/bash "${USERNAME}"; \
        chown -R "${USER_UID}:${USER_GID}" /cache /opt/venv; \
    fi

# Application layer.
COPY . /app
RUN set -eux; \
    if [ "${USER_UID}" != "0" ]; then chown -R "${USER_UID}:${USER_GID}" /app; fi

USER ${USER_UID}:${USER_GID}

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "--frozen", "python", "-m", "src"]
