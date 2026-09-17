FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir poetry

COPY pyproject.toml poetry.lock ./
COPY ingest ./ingest
COPY retrieval ./retrieval
COPY agent ./agent
COPY memory ./memory
COPY guardrails ./guardrails
COPY eval ./eval
COPY serving ./serving

RUN poetry config virtualenvs.create false && poetry install --only main --no-interaction

# The index is built at image build time and shipped inside the container:
# cold start never depends on GitHub, and a GitHub outage never breaks the
# demo (see docs/SPEC.md section 5). A scheduled rebuild refreshes the image.
RUN python -m ingest.fetch /tmp/proposals \
    && python -m ingest.build_index /tmp/proposals /app/chunks.jsonl \
    && rm -rf /tmp/proposals

CMD ["python", "-c", "print(f'{sum(1 for _ in open(\"/app/chunks.jsonl\"))} chunks baked into this image')"]
