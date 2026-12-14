# The testbed service. By default it replays recorded runs, so it needs no key and no agent.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --no-cache

COPY skills ./skills
COPY examples ./examples
COPY data/processed/recorded_runs.jsonl ./data/processed/

RUN useradd --create-home app && mkdir /data && chown app /data
USER app
ENV PATH=/app/.venv/bin:$PATH TESTBED_DB=/data/testbed.db PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s CMD ["python", "-c", \
  "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["skills-testbed", "serve", "--host", "0.0.0.0"]
