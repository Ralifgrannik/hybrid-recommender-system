# Hybrid Recommender System

[![CI](https://github.com/Ralifgrannik/hybrid-recommender-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Ralifgrannik/hybrid-recommender-system/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11--3.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Production-style movie recommendation platform combining confidence-weighted
implicit ALS, content retrieval and popularity fallback. The repository covers
the complete ML lifecycle: data ingestion, temporal evaluation, artifact
versioning, online inference, feedback collection, caching, monitoring,
experiment tracking and a user-facing demo.

> The included catalogue is synthetic and exists only for a zero-download smoke
> test. The full workflow supports the official
> [MovieLens latest-small dataset](https://grouplens.org/datasets/movielens/latest/).

## Why this project exists

Recommendation systems are not only model-training tasks. A production service
also needs candidate generation, ranking, cold-start behavior, low-latency
serving, feedback ingestion, reproducible evaluation and operational visibility.
This project implements those concerns as explicit, testable components.

## Architecture

```mermaid
flowchart LR
    A[MovieLens / events] --> B[Temporal split]
    B --> C[Implicit ALS]
    B --> D[TF-IDF content model]
    B --> E[Popularity baseline]
    C --> F[Versioned artifact]
    D --> F
    E --> F
    F --> G[Faiss or NumPy retrieval]
    G --> H[Weighted hybrid ranking]
    H --> I[MMR diversity reranking]
    I --> J[FastAPI]
    J <--> K[Redis cache]
    J --> L[PostgreSQL feedback]
    J --> M[Prometheus]
    M --> N[Grafana]
    J --> O[Streamlit demo]
    C --> P[MLflow]
```

## ML design

### Candidate generation

- **Collaborative retrieval:** a confidence-weighted implicit-feedback ALS
  implementation based on positive ratings;
- **Content retrieval:** TF-IDF features built from titles and genres;
- **Popularity fallback:** a log-scaled interaction prior for unknown users;
- **Optional Two-Tower model:** PyTorch user/item towers with negative sampling;
- **Optional Faiss index:** exact inner-product search with an automatic NumPy
  fallback, keeping local installation simple.

### Ranking

The service normalizes and blends the three retrieval scores. It then applies
maximal marginal relevance using genre overlap to trade a configurable amount of
relevance for catalogue diversity.

### Evaluation

The training pipeline uses a temporal leave-one-out split: the latest positive
interaction of every eligible user becomes the test item. It reports:

- `HitRate@K` and `Recall@K`;
- `NDCG@K`;
- catalogue coverage;
- number of evaluated users.

Every training run writes `artifacts/recommender.metrics.json`. When
`MLFLOW_TRACKING_URI` is configured, the same parameters, metrics and model
artifact are logged to MLflow.

The deterministic smoke test on the bundled synthetic catalogue currently
produces the following results (`K=10`, 10 held-out users):

| Metric | Value |
|---|---:|
| HitRate / Recall@10 | 0.600 |
| NDCG@10 | 0.279 |
| Catalogue coverage@10 | 0.950 |

These numbers verify the pipeline only; they are not presented as a benchmark
because the synthetic sample contains just 20 fictional items.

## Quick start with Docker

Docker Compose starts the API, interactive demo, PostgreSQL, Redis, Prometheus,
Grafana and MLflow:

```bash
docker compose up --build
```

The API container automatically trains a small artifact from the bundled
synthetic dataset on first start.

| Service | URL | Purpose |
|---|---|---|
| Streamlit | <http://localhost:8501> | Interactive recommendation demo |
| FastAPI docs | <http://localhost:8000/docs> | API playground |
| Grafana | <http://localhost:3000> | Operational dashboard (`admin` / `admin`) |
| Prometheus | <http://localhost:9090> | Raw metrics and queries |
| MLflow | <http://localhost:5000> | Experiment tracking UI |

## Local installation

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
python -m training.train \
  --data-dir data/sample \
  --artifact-path artifacts/recommender.joblib
uvicorn app.main:app --reload
```

Run the UI separately:

```bash
python -m pip install -e ".[demo]"
streamlit run demo/app.py
```

## Train on MovieLens

Download the approximately 1 MB latest-small archive from GroupLens and train:

```bash
python -m scripts.download_movielens
python -m training.train \
  --data-dir data/ml-latest-small \
  --artifact-path artifacts/recommender.joblib \
  --factors 32 \
  --iterations 10
```

MovieLens is downloaded at runtime and is not redistributed by this repository.
Review the dataset terms included by GroupLens before using it.

### Optional Two-Tower retrieval

```bash
python -m pip install -e ".[deep]"
python -m training.two_tower \
  --ratings data/ml-latest-small/ratings.csv \
  --output artifacts/two_tower_embeddings.npz
```

The exported user and item matrices follow the same inner-product retrieval
contract as the ALS artifact.

## API

### Get recommendations

```bash
curl "http://localhost:8000/v1/recommendations/1?limit=10&diversity=0.15"
```

Cold-start requests may include one or more preferred genres:

```bash
curl "http://localhost:8000/v1/recommendations/999?genres=Sci-Fi&genres=Adventure"
```

Example response:

```json
{
  "user_id": 1,
  "model_version": "hybrid-20260815-120000",
  "retrieval_backend": "numpy",
  "cache": "miss",
  "cold_start": false,
  "generated_at": "2026-08-15T12:00:00Z",
  "recommendations": [
    {
      "item_id": 20,
      "title": "Final Frame (2022)",
      "genres": ["Drama", "Thriller"],
      "score": 0.61,
      "reason": "collaborative"
    }
  ]
}
```

### Record feedback

```bash
curl -X POST http://localhost:8000/v1/events \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "item_id": 20, "event_type": "click"}'
```

Accepted event types are `view`, `click`, `like`, `purchase` and `rating`.
Events are written to PostgreSQL when `DATABASE_URL` is set; otherwise the API
uses an in-memory store for development. A new event invalidates that user's
cached recommendations.

### Operations

| Endpoint | Purpose |
|---|---|
| `GET /health` | Process liveness |
| `GET /ready` | Artifact readiness and active version |
| `GET /v1/models/current` | Model metadata and retrieval backend |
| `GET /metrics` | Prometheus exposition endpoint |

## Observability

The API publishes:

- request count and request latency by route/status;
- recommendation latency split by cache hit/miss;
- Redis/memory cache hit and miss counts;
- feedback events by type;
- model readiness.

Grafana is provisioned automatically with request rate, p95 inference latency,
cache efficiency, feedback volume and model readiness panels.

## Testing and quality

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest --cov=app --cov=recommender --cov=training --cov-report=term-missing
```

The test suite covers ALS fitting, seen-item filtering, artifact validation,
temporal splitting, cold-start recommendations, diversity reranking, API
contracts, cache behavior, feedback invalidation and Prometheus metrics.

The GitHub Actions workflow also trains a smoke-test artifact and builds the
Docker image.

## Load test

With the API running:

```bash
python -m scripts.load_test --requests 500 --concurrency 20
```

The command reports mean, p50, p95 and p99 client-side latency and the failure
count. Results depend on hardware, cache state and the selected retrieval
backend, so benchmark numbers are not hard-coded in this README.

## Repository structure

```text
.
├── app/                    # FastAPI, cache, event store and metrics
├── recommender/            # ALS, retrieval, hybrid ranking and MMR
├── training/               # Data split, evaluation, training and Two-Tower
├── demo/                   # Streamlit UI
├── scripts/                # Dataset download, bootstrap and load test
├── tests/                  # Unit and API integration tests
├── monitoring/             # Prometheus and Grafana provisioning
├── data/sample/            # Synthetic smoke-test data
├── artifacts/              # Generated, versioned model artifacts
├── Dockerfile
└── docker-compose.yml
```

## Production considerations

- Model files are immutable and loaded once per API process.
- Raw recommendation requests are not persisted.
- Feedback events include the serving model version for later attribution.
- Cache keys include model version and ranking parameters.
- Artifact validation fails fast on mapping or tensor-shape mismatches.
- PostgreSQL and Redis are optional locally but enabled in Docker Compose.
- Exact Faiss/NumPy retrieval is appropriate for MovieLens-small; larger
  catalogues should use an ANN index selected from measured recall/latency data.

## Limitations

- The bundled data is synthetic and too small for meaningful model comparison.
- MovieLens contains explicit ratings; this project converts ratings above the
  threshold into weighted implicit feedback.
- Offline relevance metrics do not predict online business impact.
- The API records feedback but scheduled incremental retraining is a roadmap
  item.
- Genre-based diversity is transparent but less expressive than embedding-based
  semantic diversity.

## Roadmap

- add scheduled retraining with a workflow orchestrator;
- add point-in-time feature generation and data-quality validation;
- compare ALS and Two-Tower retrieval on the same split;
- add a learned LightGBM ranking stage;
- publish a versioned MovieLens artifact with checksum;
- add drift monitoring for user/item factor norms;
- deploy the demo and run an online interleaving experiment.

## Author

Developed by [Ralifgrannik](https://github.com/Ralifgrannik).
