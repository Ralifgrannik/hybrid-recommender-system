.PHONY: install test lint format train run demo compose benchmark

install:
	python -m pip install -e ".[dev,ops,demo]"

test:
	pytest --cov=app --cov=recommender --cov=training --cov-report=term-missing

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

train:
	python -m training.train --data-dir data/sample --artifact-path artifacts/recommender.joblib

run: train
	uvicorn app.main:app --reload

demo:
	streamlit run demo/app.py

compose:
	docker compose up --build

benchmark:
	python -m scripts.load_test --requests 500 --concurrency 20

