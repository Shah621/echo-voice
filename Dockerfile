# syntax=docker/dockerfile:1.7
FROM ghcr.io/astral-sh/uv:0.13.13 AS uv

FROM python:3.12.16-slim-bookworm AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra local --extra webrtc --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra local --extra webrtc

FROM python:3.12.16-slim-bookworm
RUN useradd --uid 10001 --create-home echo
COPY --from=build /opt/venv /opt/venv
COPY configs /app/configs
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 HF_HOME=/app/models/hf
WORKDIR /app
RUN mkdir -p /app/models && chown -R echo /app
USER 10001
EXPOSE 8700
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8700/healthz', timeout=2).status == 200 else 1)" || exit 1
ENTRYPOINT ["echo-voice"]
CMD ["serve"]
