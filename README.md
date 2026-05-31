# Demanda Yakima - Predicción semanal con XGBoost

Pipeline reproducible y dockerizado para predecir la demanda semanal por
(máquina × producto) del cliente Yakima (Moneta Market). Inspirado en el paper
articulo-marco-machine-learning.pdf. Tracking de experimentos con MLflow.

## Requisitos
- Docker + docker-compose
- uv
- macOS: `libomp` para XGBoost (`brew install libomp`)

## Instalación
```bash
uv sync          # crea el entorno e instala dependencias desde uv.lock
cp .env.example .env
```

## Uso rápido
```bash
# 1. Levantar MLflow
docker compose up -d mlflow            # UI en http://localhost:5001

# 2. (una vez) restaurar backup y extraer datos
docker compose --profile extract up -d mssql
bash scripts/restore_bak.sh
uv run python -m demanda.etl.schema_discovery   # explora esquema -> data_dictionary
uv run python -m demanda.etl.extract            # -> data/raw/transactions.parquet

# 3. Correr el pipeline completo
uv run python -m demanda.pipeline
```

## Documentación
- docs/bitacora.md - diario del proyecto
- docs/experiments/ - fichas por experimento
- docs/adr/ - decisiones de diseño
- docs/superpowers/specs/ y docs/superpowers/plans/ - spec y plan
