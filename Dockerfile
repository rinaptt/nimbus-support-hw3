FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

FROM base AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.15 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY uv.lock pyproject.toml /app/

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

COPY nimbus/ /app/nimbus/
COPY data/ /app/data/
COPY conf/ /app/conf/
COPY prompts/ /app/prompts/
COPY tests/ /app/tests/

FROM base
WORKDIR /app

COPY --from=builder /app /app

RUN mkdir -p /root/.cache/fastembed /app/results

ENV PATH="/app/.venv/bin:$PATH"
