# syntax=docker/dockerfile:1
# Thaman: the web server and its worker in one container, made for a host with 512 MB.
FROM python:3.12-slim-trixie AS build

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /bin/uv
WORKDIR /app

# The packages first: they change less often than the code.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY science ./science
COPY thaman ./thaman
RUN .venv/bin/python -m compileall -q science thaman


FROM python:3.12-slim-trixie

# One thread for linear algebra (the matrices are small), and two heaps instead of one for each core: this keeps the
# worker small.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    ENV=production \
    LOG_FORMAT=json \
    HOST=0.0.0.0 \
    PORT=4020

RUN useradd --uid 10001 --no-create-home thaman
WORKDIR /app
COPY --from=build /app /app
USER thaman
EXPOSE 4020

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/v1/health', timeout=4)"]

# Migrates the database, reads the first morning, starts the worker and serves. SIGTERM ends both processes.
CMD ["python", "-m", "thaman"]
