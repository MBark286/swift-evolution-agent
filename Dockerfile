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

CMD ["python", "-c", "print('swift-evolution-agent skeleton')"]
