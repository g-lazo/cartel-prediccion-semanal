.PHONY: mlflow extract pipeline test

mlflow:
	docker compose up -d mlflow

extract:
	uv run python -m demanda.etl.extract

pipeline:
	uv run python -m demanda.pipeline

test:
	uv run pytest -v
