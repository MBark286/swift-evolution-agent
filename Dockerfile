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

# The index is built at image build time and shipped inside the container, so
# the build is reproducible from a clean machine and the result never depends
# on GitHub being up at run time.
#
# Nothing is deployed from this image. The app runs locally on Apple Silicon
# and the demo is a recording of it. What the image is still for is the check
# that CI runs on every change: that the package installs on Linux, with no
# Apple-only dependency reachable from the main dependency group, and that
# ingest produces the index from the sources with one command.
RUN python -m ingest.fetch /tmp/proposals \
    && python -m ingest.build_index /tmp/proposals /app/chunks.jsonl \
    && rm -rf /tmp/proposals

CMD ["python", "-c", "print(f'{sum(1 for _ in open(\"/app/chunks.jsonl\"))} chunks baked into this image')"]
