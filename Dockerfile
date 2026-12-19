#checkov:skip=CKV_DOCKER_2: Compose adds a healthcheck to the API service; CLI containers are one-shot.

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

FROM builder AS aider-builder

COPY aider/pyproject.toml aider/uv.lock /opt/aider/

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_PYTHON_DOWNLOADS=automatic

RUN uv python install 3.12 \
    && uv sync --project /opt/aider --locked --no-dev --no-install-project --python 3.12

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

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/.venv /app/.venv
COPY --from=aider-builder /opt/aider/.venv /opt/aider/.venv
COPY --from=aider-builder /opt/uv-python /opt/uv-python
COPY demo/pricing.py /workspace/demo/pricing.py

RUN git -C /workspace/demo init --quiet -b main \
    && git -C /workspace/demo add -- pricing.py \
    && git -C /workspace/demo -c user.name=AgentFoundry \
        -c user.email=agentfoundry@localhost commit --quiet -m "demo baseline" \
    && chown -R 10001:10001 /workspace/demo /opt/aider /opt/uv-python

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
