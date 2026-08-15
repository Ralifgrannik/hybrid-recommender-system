FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --system app && useradd --system --gid app --create-home app

COPY pyproject.toml README.md LICENSE ./
COPY app ./app
COPY recommender ./recommender
COPY training ./training
COPY scripts ./scripts
COPY demo ./demo
COPY data/sample ./data/sample
COPY artifacts/README.md ./artifacts/README.md

RUN python -m pip install --upgrade pip && python -m pip install ".[ops,demo]"

RUN mkdir -p /app/artifacts && chown -R app:app /app
USER app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

