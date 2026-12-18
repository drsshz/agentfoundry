FROM python:3.13.18-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /usr/local/bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/var/cache/huggingface \
    HF_HUB_CACHE=/var/cache/huggingface/hub \
    HOME=/tmp

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-dev --no-editable \
    && useradd --create-home --user-group --uid 10001 decider \
    && mkdir -p /var/cache/huggingface /tmp \
    && chown -R 10001:10001 /app /var/cache/huggingface /tmp

ENV PATH="/app/.venv/bin:$PATH"

HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --retries=12 \
    CMD ["python", "-c", "import os, urllib.request; response = urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"DECIDER_PORT\", \"8000\")}/ping', timeout=2); exit(0 if response.status == 200 else 1)"]

USER 10001:10001

EXPOSE 8000
