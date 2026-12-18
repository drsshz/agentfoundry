#checkov:skip=CKV_DOCKER_2: One-shot CLI; healthcheck will be added with the API server.

FROM python:3.13.18-slim-trixie AS base

FROM base AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /usr/local/bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./

RUN uv sync --locked --no-dev --no-install-project

COPY src/ ./src/

RUN uv sync --locked --no-dev --no-editable

FROM base AS integration

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /usr/local/bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./

RUN uv sync --locked --no-install-project

COPY src/ ./src/
COPY tests/ ./tests/

RUN uv sync --locked --no-editable \
    && useradd --create-home --user-group --uid 10001 agentfoundry \
    && chown -R 10001:10001 /app

FROM base AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN useradd --create-home --user-group --uid 10001 agentfoundry

COPY --from=builder /app/.venv /app/.venv

USER 10001:10001

CMD ["agentfoundry"]

FROM builder AS model-init

RUN uv sync --locked --no-dev --extra model-init --no-editable \
    && useradd --create-home --user-group --uid 10001 agentfoundry \
    && mkdir -p /var/cache/huggingface \
    && chown -R 10001:10001 /app /var/cache/huggingface

ENV HOME=/home/agentfoundry \
    HF_HOME=/var/cache/huggingface \
    HF_HUB_CACHE=/var/cache/huggingface/hub

USER 10001:10001

ENTRYPOINT ["agentfoundry-model-init"]
