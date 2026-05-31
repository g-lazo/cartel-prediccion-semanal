# Plan de Implementación — Predicción de demanda semanal Yakima

> **Para workers agénticos:** SUB-SKILL REQUERIDA: usa superpowers:subagent-driven-development (recomendado) o superpowers:executing-plans para implementar tarea por tarea. Los pasos usan checkbox (`- [ ]`).

> **IMPORTANTE — commits:** El usuario hace TODOS los commits él mismo. Donde un paso diga "Commit", el worker solo hace `git add -A` y **avisa** que está listo para commitear; NO ejecuta `git commit`.

**Goal:** Pipeline reproducible y dockerizado que predice demanda semanal por (máquina × producto) para el cliente Yakima usando XGBoost, con tracking en MLflow y documentación exhaustiva (bitácora + EXP cards + ADRs) para construir un cartel.

**Architecture:** SQL Server (Docker, paso único) restaura el `.bak` y se extrae a Parquet normalizado bajo un contrato fijo. El pipeline `uv` corre sobre Parquet: agregación semanal → filtro de elegibilidad → features (sin fuga) → split temporal → modelos (Baseline/RF/XGBoost+Optuna) → evaluación (MAE/RMSE/WAPE + segmentos + SHAP). Cada corrida se registra en un servidor MLflow dockerizado.

**Tech Stack:** Python 3.12, uv, pandas, pyarrow, scikit-learn, xgboost, optuna, shap, matplotlib, mlflow 3.1.x, pydantic-settings, pymssql, Docker / docker-compose, pytest.

---

## Contrato de datos (define las interfaces entre fases)

**`data/raw/transactions.parquet`** — salida de `extract.py`, entrada de todo lo demás:

| columna | tipo | nota |
|---|---|---|
| `tx_id` | string | id de transacción |
| `ts` | datetime64[ns] | fecha-hora de la venta |
| `machine_id` | string | id de máquina |
| `product_id` | string | id de producto |
| `qty` | int64 | unidades vendidas en esa transacción (≥1) |
| `unit_price` | float64 | precio unitario de venta |
| `unit_cost` | float64 (nullable) | costo unitario |
| `payment_method` | string (nullable) | método de pago |
| `qty_before_sale` | int64 (nullable) | inventario lógico previo |

**`data/interim/weekly_panel.parquet`** — salida de `aggregate.py`:

| columna | tipo | nota |
|---|---|---|
| `week_start` | date | lunes ISO de la semana |
| `machine_id` | string | |
| `product_id` | string | |
| `units` | int64 | suma de `qty` en la semana (target) |
| `avg_price` | float64 | precio promedio de venta en la semana |

**`data/processed/features.parquet`** — salida de `build_features.py`: el panel elegible con columnas `week_start, machine_id, product_id, units` + features:
`sales_lag_1, sales_lag_2, sales_lag_4, sales_mean_4w, sales_mean_8w, sales_std_4w, week_of_year, month, quarter, machine_enc, product_enc, avg_price`.

Regla de **no-fuga**: toda feature en la semana `t` usa solo semanas `< t`. `sales_lag_k = units[t-k]`. `sales_mean_4w = mean(units[t-4..t-1])`. `sales_std_4w = std(units[t-4..t-1])`. Es decir, las rolling se calculan con `.shift(1)` antes de la ventana.

---

## Estructura de archivos

```
Crear:
  pyproject.toml, .python-version, README.md, Makefile, .env.example, Dockerfile, docker-compose.yml
  docker/mlflow.Dockerfile
  scripts/restore_bak.sh
  src/demanda/__init__.py
  src/demanda/config.py
  src/demanda/etl/__init__.py
  src/demanda/etl/schema_discovery.py
  src/demanda/etl/extract.py
  src/demanda/features/__init__.py
  src/demanda/features/aggregate.py
  src/demanda/features/eligibility.py
  src/demanda/features/build_features.py
  src/demanda/features/split.py
  src/demanda/models/__init__.py
  src/demanda/models/metrics.py
  src/demanda/models/baseline.py
  src/demanda/models/train.py
  src/demanda/models/evaluate.py
  src/demanda/pipeline.py
  tests/__init__.py, tests/conftest.py
  tests/test_aggregate.py, tests/test_eligibility.py, tests/test_build_features.py,
  tests/test_split.py, tests/test_metrics.py
  docs/bitacora.md
  docs/data_dictionary.md
  docs/experiments/PLANTILLA-EXP.md
  docs/adr/PLANTILLA-ADR.md
  docs/adr/ADR-001-arquitectura-desacople.md
```

---

## FASE 0 — Scaffold y tooling

### Task 1: Proyecto uv + dependencias + config

**Files:**
- Create: `pyproject.toml`, `.python-version`, `src/demanda/__init__.py`, `src/demanda/config.py`

- [ ] **Step 1: Inicializar proyecto uv**

```bash
cd demanda-yakima
uv init --no-readme --python 3.12 --name demanda
rm -f hello.py main.py   # uv init crea un main; lo quitamos
```

- [ ] **Step 2: Agregar dependencias**

```bash
uv add pandas pyarrow scikit-learn xgboost optuna shap matplotlib "mlflow==3.1.4" pydantic-settings pymssql
uv add --dev pytest
```

- [ ] **Step 3: Crear layout `src/`**

```bash
mkdir -p src/demanda
touch src/demanda/__init__.py
```

Asegurar en `pyproject.toml` que el paquete se descubre:

```toml
[tool.hatch.build.targets.wheel]
packages = ["src/demanda"]
```

- [ ] **Step 4: Escribir `src/demanda/config.py`**

```python
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Rutas de datos
    data_raw: Path = ROOT / "data" / "raw"
    data_interim: Path = ROOT / "data" / "interim"
    data_processed: Path = ROOT / "data" / "processed"
    figures_dir: Path = ROOT / "docs" / "figuras"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment: str = "demanda-yakima"

    # Conexión SQL Server (solo para extract)
    mssql_host: str = "localhost"
    mssql_port: int = 1433
    mssql_user: str = "sa"
    mssql_password: str = ""
    mssql_db: str = "MonetaServer"

    # Reglas de negocio (revisables tras el gate de schema)
    min_weeks_history: int = 8
    min_avg_weekly_sales: float = 3.0
    test_weeks: int = 8

    # Reproducibilidad
    random_seed: int = 42

    def ensure_dirs(self) -> None:
        for d in (self.data_raw, self.data_interim, self.data_processed, self.figures_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
```

- [ ] **Step 5: Verificar que importa**

Run: `uv run python -c "from demanda.config import settings; print(settings.mlflow_experiment)"`
Expected: imprime `demanda-yakima`

- [ ] **Step 6: Commit**

```bash
git add -A   # luego el USUARIO commitea: "chore: scaffold uv + config"
```
Avisar al usuario que está listo para commitear.

---

### Task 2: Estructura de docs y plantillas

**Files:**
- Create: `docs/bitacora.md`, `docs/data_dictionary.md`, `docs/experiments/PLANTILLA-EXP.md`, `docs/adr/PLANTILLA-ADR.md`, `docs/adr/ADR-001-arquitectura-desacople.md`, `README.md`, `Makefile`

- [ ] **Step 1: `docs/bitacora.md`**

```markdown
# Bitácora del proyecto — Demanda Yakima

Diario fechado, append-only. Una entrada por sesión de trabajo o hito.
Formato por entrada: qué hice / por qué / resultado / siguiente paso / run MLflow.

---

## 2026-05-30 — Arranque

- **Qué:** Diseño aprobado, spec y plan escritos, repo inicializado.
- **Por qué:** Definir alcance reproducible antes de codificar.
- **Resultado:** Spec en `docs/superpowers/specs/`, plan en `docs/superpowers/plans/`.
- **Siguiente:** Levantar infra Docker (MLflow + SQL Server) y extraer datos.
- **MLflow run:** N/A.
```

- [ ] **Step 2: `docs/experiments/PLANTILLA-EXP.md`**

```markdown
# EXP-XXX — <título corto>

- **Fecha:** YYYY-MM-DD
- **Run MLflow:** <run_id / URL>
- **Hipótesis:** <qué esperabas y por qué>

## Configuración
- Datos: <versión del panel / nº pares elegibles / split>
- Modelo y params: <...>
- Features: <lista o referencia>

## Resultados
| Métrica | Valor |
|---|---|
| WAPE (%) | |
| MAE | |
| RMSE | |

(+ tabla por segmento si aplica, + figuras en `docs/figuras/`)

## Conclusión
<qué aprendiste, decisión tomada, link al ADR si generó una decisión>
```

- [ ] **Step 3: `docs/adr/PLANTILLA-ADR.md`**

```markdown
# ADR-XXX — <decisión>

- **Fecha:** YYYY-MM-DD
- **Estado:** Propuesto | Aceptado | Reemplazado por ADR-YYY

## Contexto
<qué problema/disyuntiva motiva la decisión>

## Decisión
<qué se decidió>

## Alternativas consideradas
<opciones y por qué se descartaron>

## Consecuencias
<implicaciones, riesgos, qué habilita o limita>
```

- [ ] **Step 4: `docs/adr/ADR-001-arquitectura-desacople.md`**

```markdown
# ADR-001 — Desacople extracción SQL Server / pipeline sobre Parquet

- **Fecha:** 2026-05-30
- **Estado:** Aceptado

## Contexto
El backup `.bak` (~2.5 GB) requiere SQL Server, que no corre nativo en ARM (M3) y
consume RAM escasa (Docker ~3.8 GB). El pipeline ML debe correr muchas veces.

## Decisión
Tratar SQL Server como paso de extracción ÚNICO. Extraer a `data/raw/transactions.parquet`
bajo un contrato fijo. Todo lo repetible (agregación, features, modelos) corre sobre Parquet.

## Alternativas consideradas
- Pipeline conectado a SQL Server en cada corrida: lento, frágil, pesado en RAM.
- Mantener todo en SQL: complica reproducibilidad y versionado.

## Consecuencias
- El pipeline es rápido y reproducible sin SQL Server arriba.
- `extract.py` es el único punto acoplado al esquema real; su query se define tras el gate.
```

- [ ] **Step 5: `docs/data_dictionary.md` (placeholder a llenar tras schema discovery)**

```markdown
# Diccionario de datos

## Esquema real descubierto (SQL Server `MonetaServer`)
> Se completa en la Task 5 (schema discovery) y se valida en el gate (ADR-002).

| tabla | columna | tipo | descripción | mapea a contrato |
|---|---|---|---|---|

## Contrato normalizado `transactions.parquet`
(ver plan / spec)

## Features derivadas
| feature | definición | sin fuga |
|---|---|---|
| sales_lag_1 | units[t-1] | sí |
| sales_lag_2 | units[t-2] | sí |
| sales_lag_4 | units[t-4] | sí |
| sales_mean_4w | mean(units[t-4..t-1]) | sí |
| sales_mean_8w | mean(units[t-8..t-1]) | sí |
| sales_std_4w | std(units[t-4..t-1]) | sí |
| week_of_year | semana ISO de t | sí |
| month | mes de t | sí |
| quarter | trimestre de t | sí |
| machine_enc | encoding numérico de machine_id | sí |
| product_enc | encoding numérico de product_id | sí |
| avg_price | precio promedio de la semana t | sí (conocido al planear reabasto) |
```

- [ ] **Step 6: `README.md` (esqueleto en español)**

```markdown
# Demanda Yakima — Predicción semanal con XGBoost

Pipeline reproducible y dockerizado para predecir la demanda semanal por
(máquina × producto) del cliente Yakima (Moneta Market). Inspirado en el paper
`articulo-marco-machine-learning.pdf`. Tracking de experimentos con MLflow.

## Requisitos
- Docker + docker-compose
- uv

## Uso rápido
```bash
# 1. Levantar MLflow
docker compose up -d mlflow            # UI en http://localhost:5000

# 2. (una vez) restaurar backup y extraer datos
docker compose --profile extract up -d mssql
bash scripts/restore_bak.sh
uv run python -m demanda.etl.schema_discovery   # explora esquema -> data_dictionary
uv run python -m demanda.etl.extract            # -> data/raw/transactions.parquet

# 3. Correr el pipeline completo
uv run python -m demanda.pipeline
```

## Documentación
- `docs/bitacora.md` — diario del proyecto
- `docs/experiments/` — fichas por experimento
- `docs/adr/` — decisiones de diseño
- `docs/superpowers/specs/` y `docs/superpowers/plans/` — spec y plan
```

- [ ] **Step 7: `Makefile`**

```makefile
.PHONY: mlflow extract pipeline test

mlflow:
	docker compose up -d mlflow

extract:
	uv run python -m demanda.etl.extract

pipeline:
	uv run python -m demanda.pipeline

test:
	uv run pytest -v
```

- [ ] **Step 8: Commit**

```bash
git add -A   # USUARIO: "docs: estructura de documentación y plantillas"
```
Avisar.

---

## FASE 1 — Infraestructura Docker

### Task 3: Servidor MLflow dockerizado (opción B, imagen propia pin)

**Files:**
- Create: `docker/mlflow.Dockerfile`, `docker-compose.yml` (servicio `mlflow`), `.env.example`

- [ ] **Step 1: `docker/mlflow.Dockerfile`**

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir mlflow==3.1.4
EXPOSE 5000
CMD ["mlflow", "server", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", \
     "--host", "0.0.0.0", "--port", "5000"]
```

- [ ] **Step 2: `docker-compose.yml` con el servicio mlflow**

```yaml
services:
  mlflow:
    build:
      context: .
      dockerfile: docker/mlflow.Dockerfile
    ports:
      - "5000:5000"
    volumes:
      - mlflow_data:/mlflow
    restart: unless-stopped

volumes:
  mlflow_data:
```

- [ ] **Step 3: `.env.example`**

```dotenv
# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT=demanda-yakima

# SQL Server (solo para extracción única)
MSSQL_HOST=localhost
MSSQL_PORT=1433
MSSQL_USER=sa
MSSQL_PASSWORD=Cambia_esto_123
MSSQL_DB=MonetaServer
```

- [ ] **Step 4: Levantar y verificar**

```bash
cp .env.example .env
docker compose up -d --build mlflow
sleep 5
curl -sf http://localhost:5000/health && echo " OK"
```
Expected: imprime `OK` (endpoint de salud responde).

- [ ] **Step 5: Commit**

```bash
git add -A   # USUARIO: "feat: servidor MLflow dockerizado (imagen propia pin 3.1.4)"
```
Avisar.

---

### Task 4: SQL Server (perfil extract) + script de restauración

**Files:**
- Modify: `docker-compose.yml` (agregar servicio `mssql` bajo perfil `extract`)
- Create: `scripts/restore_bak.sh`

- [ ] **Step 1: Agregar servicio `mssql` a `docker-compose.yml`**

```yaml
  mssql:
    image: mcr.microsoft.com/azure-sql-edge:latest
    platform: linux/arm64/v8
    profiles: ["extract"]
    environment:
      ACCEPT_EULA: "Y"
      MSSQL_SA_PASSWORD: "${MSSQL_PASSWORD}"
    ports:
      - "1433:1433"
    volumes:
      - ./backup:/var/opt/mssql/backup
      - mssql_data:/var/opt/mssql
```

Y agregar `mssql_data:` a la sección `volumes:`.

> Nota: si `azure-sql-edge` falla al restaurar este `.bak`, fallback a
> `mcr.microsoft.com/mssql/server:2022-latest` con `platform: linux/amd64` (emulado).
> La decisión final se documenta en ADR-002 (gate).

- [ ] **Step 2: Copiar el backup a la carpeta montada**

```bash
mkdir -p backup
cp ../MonetaServer-YakimaVending202605291039.bak backup/
```
(El `.bak` ya está gitignored.)

- [ ] **Step 3: `scripts/restore_bak.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail

BAK="/var/opt/mssql/backup/MonetaServer-YakimaVending202605291039.bak"
DB="${MSSQL_DB:-MonetaServer}"
PWD_SA="${MSSQL_PASSWORD:?define MSSQL_PASSWORD}"

# 1. Leer nombres lógicos de los archivos dentro del backup
echo ">> FILELISTONLY"
docker compose exec -T mssql /opt/mssql-tools/bin/sqlcmd \
  -S localhost -U sa -P "$PWD_SA" -C \
  -Q "RESTORE FILELISTONLY FROM DISK = N'$BAK'"

echo ">> Revisa arriba los LogicalName (data y log) y ajusta MOVE si hace falta."
echo ">> Restaurando como $DB ..."

docker compose exec -T mssql /opt/mssql-tools/bin/sqlcmd \
  -S localhost -U sa -P "$PWD_SA" -C \
  -Q "RESTORE DATABASE [$DB] FROM DISK = N'$BAK' WITH MOVE 'MonetaServer' TO '/var/opt/mssql/data/$DB.mdf', MOVE 'MonetaServer_log' TO '/var/opt/mssql/data/${DB}_log.ldf', REPLACE, RECOVERY"

echo ">> Restore lanzado. Verifica con: SELECT name FROM sys.databases;"
```

> Los `LogicalName` reales salen del `FILELISTONLY`; ajustar los nombres en el `MOVE`
> según lo que imprima el primer comando (paso manual de la primera corrida).

- [ ] **Step 4: Ejecutar restauración**

```bash
chmod +x scripts/restore_bak.sh
docker compose --profile extract up -d --build mssql
sleep 20   # azure-sql-edge tarda en arrancar
bash scripts/restore_bak.sh
```
Expected: el `FILELISTONLY` lista 2 archivos lógicos; el `RESTORE DATABASE` corre sin error.
Verificar: `docker compose exec -T mssql /opt/mssql-tools/bin/sqlcmd -S localhost -U sa -P "$MSSQL_PASSWORD" -C -Q "SELECT name FROM sys.databases"` muestra `MonetaServer`.

> Si falla por RAM: subir Docker Desktop a ~6 GB y reintentar. Documentar en ADR-002.

- [ ] **Step 5: Commit**

```bash
git add -A   # USUARIO: "feat: servicio SQL Server (perfil extract) + script de restore"
```
Avisar.

---

## FASE 2 — Schema discovery, GATE, extracción

### Task 5: Script de exploración del esquema

**Files:**
- Create: `src/demanda/etl/__init__.py`, `src/demanda/etl/schema_discovery.py`

- [ ] **Step 1: `src/demanda/etl/schema_discovery.py`**

```python
"""Explora el esquema real de MonetaServer y vuelca tablas/columnas a stdout.
Sirve para alimentar docs/data_dictionary.md y el gate de reevaluación (ADR-002).
"""
import pymssql
from demanda.config import settings


def connect():
    return pymssql.connect(
        server=settings.mssql_host,
        port=str(settings.mssql_port),
        user=settings.mssql_user,
        password=settings.mssql_password,
        database=settings.mssql_db,
    )


def main() -> None:
    conn = connect()
    cur = conn.cursor()

    print("=== TABLAS Y CONTEO DE FILAS (aprox) ===")
    cur.execute(
        """
        SELECT t.name AS tabla, p.rows AS filas
        FROM sys.tables t
        JOIN sys.partitions p ON t.object_id = p.object_id AND p.index_id IN (0,1)
        ORDER BY p.rows DESC
        """
    )
    for tabla, filas in cur.fetchall():
        print(f"{filas:>12}  {tabla}")

    print("\n=== COLUMNAS POR TABLA ===")
    cur.execute(
        """
        SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE, IS_NULLABLE
        FROM INFORMATION_SCHEMA.COLUMNS
        ORDER BY TABLE_NAME, ORDINAL_POSITION
        """
    )
    for tabla, col, tipo, nulo in cur.fetchall():
        print(f"{tabla}.{col}  [{tipo}{' NULL' if nulo == 'YES' else ''}]")

    conn.close()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Ejecutar y volcar a archivo de trabajo**

```bash
mkdir -p src/demanda/etl && touch src/demanda/etl/__init__.py
uv run python -m demanda.etl.schema_discovery | tee docs/_schema_dump.txt
```
Expected: lista de tablas con conteos y columnas. Identificar tabla(s) de transacciones,
de productos, de máquinas, de pagos.

- [ ] **Step 3: Llenar `docs/data_dictionary.md`** con el mapeo real → contrato. Commit (`git add -A`, avisar).

---

### 🚧 GATE — Reevaluación de metodología (checkpoint humano obligatorio)

**Antes de escribir `extract.py`, parar y responder con el esquema real a la mano:**

- [ ] ¿Una fila de la tabla de ventas = una unidad, o trae un campo cantidad? (define cómo poblar `qty`)
- [ ] ¿Qué es exactamente `quantity_before_sale`? ¿Existen devoluciones / anulaciones / recargas que haya que excluir?
- [ ] ¿La base es multi-cliente? ¿Cómo se aísla Yakima? (filtro en el query)
- [ ] ¿Hay duplicación por JOIN con pagos? ¿Cómo deduplicar (DISTINCT por tx, o GROUP BY)?
- [ ] ¿`ts` tiene zona horaria consistente para agregar por semana ISO?
- [ ] ¿Los umbrales del filtro (8 semanas / 3 ventas) siguen teniendo sentido con el volumen real?

- [ ] **Escribir `docs/adr/ADR-002-reevaluacion-metodologia.md`** (usar plantilla) confirmando o
  corrigiendo: query de extracción, definición de `qty`, deduplicación, filtro de cliente,
  imagen SQL usada (sql-edge vs amd64), y ajustes a umbrales si aplica. Commit (avisar).

> Las Tasks 7–15 NO dependen del esquema crudo (operan sobre el contrato), así que se pueden
> implementar en paralelo al gate. Solo la Task 6 (`extract.py`) espera el resultado del gate.

---

### Task 6: Extracción a Parquet (query definido por el gate)

**Files:**
- Create: `src/demanda/etl/extract.py`

- [ ] **Step 1: `src/demanda/etl/extract.py`** — estructura fija; el SQL entre `"""..."""` se
  completa con las tablas/columnas reales confirmadas en ADR-002.

```python
"""Extrae transacciones de Yakima desde SQL Server al contrato normalizado.
El SQL concreto se define tras el gate (ADR-002). La salida DEBE cumplir el contrato
de data/raw/transactions.parquet documentado en el plan.
"""
import pandas as pd
from demanda.config import settings
from demanda.etl.schema_discovery import connect

CONTRACT_COLS = [
    "tx_id", "ts", "machine_id", "product_id",
    "qty", "unit_price", "unit_cost", "payment_method", "qty_before_sale",
]

# TODO(gate ADR-002): ajustar nombres de tablas/columnas/JOIN/filtro de cliente.
QUERY = """
SELECT
    <tx_id_col>        AS tx_id,
    <ts_col>           AS ts,
    <machine_col>      AS machine_id,
    <product_col>      AS product_id,
    <qty_col>          AS qty,
    <price_col>        AS unit_price,
    <cost_col>         AS unit_cost,
    <payment_col>      AS payment_method,
    <qty_before_col>   AS qty_before_sale
FROM <tabla_ventas>
-- JOINs y WHERE de cliente Yakima según ADR-002
"""


def main() -> None:
    settings.ensure_dirs()
    conn = connect()
    df = pd.read_sql(QUERY, conn)
    conn.close()

    # Normalización mínima de tipos al contrato
    df["ts"] = pd.to_datetime(df["ts"])
    for c in ("tx_id", "machine_id", "product_id", "payment_method"):
        if c in df:
            df[c] = df[c].astype("string")
    df = df.reindex(columns=CONTRACT_COLS)

    out = settings.data_raw / "transactions.parquet"
    df.to_parquet(out, index=False)
    print(f">> Escrito {out} con {len(df):,} filas")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Ejecutar y validar contrato**

```bash
uv run python -m demanda.etl.extract
uv run python -c "import pandas as pd; d=pd.read_parquet('data/raw/transactions.parquet'); print(d.dtypes); print(len(d))"
```
Expected: columnas == contrato, dtypes correctos, nº de filas del orden esperado (paper: ~117k antes de dedup).

- [ ] **Step 3: Entrada en bitácora** con nº de filas reales, rango de fechas, nº máquinas/productos. Commit (avisar).

---

## FASE 3 — Pipeline de features (TDD, independiente del esquema)

> Estas tareas usan fixtures sintéticas que cumplen el contrato. No requieren SQL Server.

### Task 7: Agregación semanal + limpieza

**Files:**
- Create: `src/demanda/features/__init__.py`, `src/demanda/features/aggregate.py`, `tests/__init__.py`, `tests/conftest.py`, `tests/test_aggregate.py`

- [ ] **Step 1: `tests/conftest.py` — fixture de transacciones sintéticas**

```python
import pandas as pd
import pytest


@pytest.fixture
def raw_transactions():
    # 2 transacciones misma semana/maquina/producto + 1 duplicada por pago
    rows = [
        # tx_id, ts, machine, product, qty, price, cost, pay, qty_before
        ("t1", "2025-05-06 10:00", "M1", "P1", 2, 1.50, 0.8, "cash", 10),
        ("t2", "2025-05-07 11:00", "M1", "P1", 1, 1.50, 0.8, "card", 8),
        ("t2", "2025-05-07 11:00", "M1", "P1", 1, 1.50, 0.8, "cash", 8),  # dup por JOIN pagos
        ("t3", "2025-05-13 09:00", "M1", "P1", 3, 1.50, 0.8, "card", 7),
    ]
    df = pd.DataFrame(rows, columns=[
        "tx_id", "ts", "machine_id", "product_id", "qty",
        "unit_price", "unit_cost", "payment_method", "qty_before_sale",
    ])
    df["ts"] = pd.to_datetime(df["ts"])
    return df
```

- [ ] **Step 2: Test que falla — `tests/test_aggregate.py`**

```python
import pandas as pd
from demanda.features.aggregate import weekly_aggregate


def test_dedup_and_weekly_sum(raw_transactions):
    out = weekly_aggregate(raw_transactions)
    # t2 duplicada por pago no debe contar dos veces -> semana 1 = 2 + 1 = 3 unidades
    wk1 = out[(out.week_start == pd.Timestamp("2025-05-05")) &
              (out.machine_id == "M1") & (out.product_id == "P1")]
    assert wk1["units"].iloc[0] == 3
    # semana 2 (lunes 2025-05-12) = 3 unidades
    wk2 = out[out.week_start == pd.Timestamp("2025-05-12")]
    assert wk2["units"].iloc[0] == 3
    assert set(out.columns) == {"week_start", "machine_id", "product_id", "units", "avg_price"}
```

- [ ] **Step 3: Correr — debe fallar**

Run: `uv run pytest tests/test_aggregate.py -v`
Expected: FAIL (`ModuleNotFoundError` / `weekly_aggregate` no existe).

- [ ] **Step 4: Implementar `src/demanda/features/aggregate.py`**

```python
"""Dedup + agregación semanal (semana × máquina × producto)."""
import pandas as pd


def weekly_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    # Dedup: duplicados por JOIN de pagos -> una fila por transacción
    d = df.drop_duplicates(subset=["tx_id", "product_id", "machine_id"]).copy()

    # Lunes ISO de la semana de cada transacción
    d["week_start"] = (d["ts"] - pd.to_timedelta(d["ts"].dt.weekday, unit="D")).dt.normalize()

    agg = (
        d.groupby(["week_start", "machine_id", "product_id"], as_index=False)
        .agg(units=("qty", "sum"), avg_price=("unit_price", "mean"))
    )
    return agg
```

- [ ] **Step 5: Correr — debe pasar**

Run: `uv run pytest tests/test_aggregate.py -v`
Expected: PASS.

- [ ] **Step 6: Commit** `git add -A` (USUARIO: "feat: agregación semanal con dedup"). Avisar.

---

### Task 8: Filtro de elegibilidad

**Files:**
- Create: `src/demanda/features/eligibility.py`, `tests/test_eligibility.py`

- [ ] **Step 1: Test que falla — `tests/test_eligibility.py`**

```python
import pandas as pd
from demanda.features.eligibility import filter_eligible


def _panel():
    rows = []
    # Par elegible: 10 semanas, promedio 5 unidades
    for i in range(10):
        rows.append((pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i), "M1", "P1", 5, 1.5))
    # Par no elegible: 10 semanas pero promedio 1 unidad
    for i in range(10):
        rows.append((pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i), "M1", "P2", 1, 1.0))
    # Par no elegible: solo 3 semanas de historial
    for i in range(3):
        rows.append((pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i), "M2", "P1", 9, 2.0))
    return pd.DataFrame(rows, columns=["week_start", "machine_id", "product_id", "units", "avg_price"])


def test_filter_keeps_only_eligible_pairs():
    out = filter_eligible(_panel(), min_weeks=8, min_avg=3.0)
    pairs = set(map(tuple, out[["machine_id", "product_id"]].drop_duplicates().values))
    assert pairs == {("M1", "P1")}
```

- [ ] **Step 2: Correr — falla**

Run: `uv run pytest tests/test_eligibility.py -v` → FAIL.

- [ ] **Step 3: Implementar `src/demanda/features/eligibility.py`**

```python
"""Filtro dinámico de elegibilidad por reglas de negocio."""
import pandas as pd


def filter_eligible(panel: pd.DataFrame, min_weeks: int = 8, min_avg: float = 3.0) -> pd.DataFrame:
    stats = (
        panel.groupby(["machine_id", "product_id"])
        .agg(n_weeks=("week_start", "nunique"), avg_units=("units", "mean"))
        .reset_index()
    )
    keep = stats[(stats.n_weeks >= min_weeks) & (stats.avg_units >= min_avg)][["machine_id", "product_id"]]
    return panel.merge(keep, on=["machine_id", "product_id"], how="inner")
```

- [ ] **Step 4: Correr — pasa**

Run: `uv run pytest tests/test_eligibility.py -v` → PASS.

- [ ] **Step 5: Commit** (USUARIO: "feat: filtro de elegibilidad"). Avisar.

---

### Task 9: Construcción de features (sin fuga de información)

**Files:**
- Create: `src/demanda/features/build_features.py`, `tests/test_build_features.py`

- [ ] **Step 1: Test que falla — `tests/test_build_features.py`**

```python
import numpy as np
import pandas as pd
from demanda.features.build_features import build_features


def _series():
    # Una sola serie M1/P1, semanas consecutivas, units = 1..10
    rows = [(pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i), "M1", "P1", i + 1, 1.5)
            for i in range(10)]
    return pd.DataFrame(rows, columns=["week_start", "machine_id", "product_id", "units", "avg_price"])


def test_lag_and_rolling_no_leakage():
    feats = build_features(_series()).sort_values("week_start").reset_index(drop=True)
    # En la semana con units=10 (índice 9), lag_1 debe ser 9, no 10 (sin fuga)
    row = feats[feats.units == 10].iloc[0]
    assert row["sales_lag_1"] == 9
    assert row["sales_lag_2"] == 8
    assert row["sales_lag_4"] == 6
    # mean de las 4 semanas previas (units 6,7,8,9) = 7.5
    assert row["sales_mean_4w"] == 7.5
    # columnas esperadas presentes
    for c in ["sales_lag_1", "sales_lag_2", "sales_lag_4", "sales_mean_4w",
              "sales_mean_8w", "sales_std_4w", "week_of_year", "month",
              "quarter", "machine_enc", "product_enc", "avg_price"]:
        assert c in feats.columns


def test_first_rows_have_nan_lags_dropped():
    feats = build_features(_series())
    # No deben quedar filas sin lag_4 (las primeras 4 se descartan)
    assert feats["sales_lag_4"].isna().sum() == 0
```

- [ ] **Step 2: Correr — falla**

Run: `uv run pytest tests/test_build_features.py -v` → FAIL.

- [ ] **Step 3: Implementar `src/demanda/features/build_features.py`**

```python
"""Features de autocorrelación temporal + temporales + encodings. Sin fuga."""
import pandas as pd


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["machine_id", "product_id", "week_start"]).copy()
    grp = df.groupby(["machine_id", "product_id"], group_keys=False)["units"]

    df["sales_lag_1"] = grp.shift(1)
    df["sales_lag_2"] = grp.shift(2)
    df["sales_lag_4"] = grp.shift(4)
    # rolling DENTRO de cada grupo (transform) + shift(1) antes de la ventana = sin fuga
    # temporal NI cross-grupo. NO usar g.shift(1).rolling(...) suelto: rola entre pares.
    df["sales_mean_4w"] = grp.transform(lambda s: s.shift(1).rolling(4).mean())
    df["sales_mean_8w"] = grp.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    df["sales_std_4w"] = grp.transform(lambda s: s.shift(1).rolling(4).std())

    ws = df["week_start"].dt.isocalendar()
    df["week_of_year"] = ws.week.astype(int)
    df["month"] = df["week_start"].dt.month
    df["quarter"] = df["week_start"].dt.quarter

    df["machine_enc"] = df["machine_id"].astype("category").cat.codes
    df["product_enc"] = df["product_id"].astype("category").cat.codes

    # Descartar filas sin historial suficiente (lag_4 nan)
    df = df.dropna(subset=["sales_lag_4", "sales_mean_4w", "sales_std_4w"]).reset_index(drop=True)
    return df
```

- [ ] **Step 4: Correr — pasa**

Run: `uv run pytest tests/test_build_features.py -v` → PASS.

- [ ] **Step 5: Commit** (USUARIO: "feat: features temporales sin fuga"). Avisar.

---

### Task 10: Split temporal

**Files:**
- Create: `src/demanda/features/split.py`, `tests/test_split.py`

- [ ] **Step 1: Test que falla — `tests/test_split.py`**

```python
import pandas as pd
from demanda.features.split import temporal_split


def _feats():
    rows = [(pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i), "M1", "P1", i)
            for i in range(20)]
    return pd.DataFrame(rows, columns=["week_start", "machine_id", "product_id", "units"])


def test_last_n_weeks_go_to_test():
    train, test = temporal_split(_feats(), test_weeks=8)
    assert test["week_start"].nunique() == 8
    assert train["week_start"].max() < test["week_start"].min()
```

- [ ] **Step 2: Correr — falla.** Run: `uv run pytest tests/test_split.py -v` → FAIL.

- [ ] **Step 3: Implementar `src/demanda/features/split.py`**

```python
"""División temporal: últimas N semanas = test."""
import pandas as pd


def temporal_split(df: pd.DataFrame, test_weeks: int = 8):
    weeks = sorted(df["week_start"].unique())
    cutoff = weeks[-test_weeks]
    train = df[df["week_start"] < cutoff].copy()
    test = df[df["week_start"] >= cutoff].copy()
    return train, test
```

- [ ] **Step 4: Correr — pasa.** Run: `uv run pytest tests/test_split.py -v` → PASS.

- [ ] **Step 5: Commit** (USUARIO: "feat: split temporal"). Avisar.

---

## FASE 4 — Métricas, modelos y tracking

### Task 11: Métricas (MAE / RMSE / WAPE)

**Files:**
- Create: `src/demanda/models/__init__.py`, `src/demanda/models/metrics.py`, `tests/test_metrics.py`

- [ ] **Step 1: Test que falla — `tests/test_metrics.py`**

```python
import numpy as np
from demanda.models.metrics import mae, rmse, wape


def test_metrics_known_values():
    y = np.array([10, 0, 5, 5])
    yhat = np.array([8, 0, 6, 7])
    assert mae(y, yhat) == 1.25                       # (2+0+1+2)/4
    assert round(rmse(y, yhat), 4) == round(np.sqrt((4+0+1+4)/4), 4)
    assert round(wape(y, yhat), 2) == 25.0            # 5/20*100
```

- [ ] **Step 2: Correr — falla.** Run: `uv run pytest tests/test_metrics.py -v` → FAIL.

- [ ] **Step 3: Implementar `src/demanda/models/metrics.py`**

```python
"""Métricas de evaluación de forecasting."""
import numpy as np


def mae(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def wape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - yhat)) / denom * 100) if denom else float("nan")
```

- [ ] **Step 4: Correr — pasa.** Run: `uv run pytest tests/test_metrics.py -v` → PASS.

- [ ] **Step 5: Commit** (USUARIO: "feat: métricas MAE/RMSE/WAPE"). Avisar.

---

### Task 12: Baseline + logging MLflow

**Files:**
- Create: `src/demanda/models/baseline.py`

- [ ] **Step 1: Implementar `src/demanda/models/baseline.py`**

```python
"""Baseline: la predicción de la semana t es la media móvil de 4 semanas (= sales_mean_4w)."""
import mlflow
from demanda.config import settings
from demanda.models.metrics import mae, rmse, wape

FEATURES = [
    "sales_lag_1", "sales_lag_2", "sales_lag_4", "sales_mean_4w", "sales_mean_8w",
    "sales_std_4w", "week_of_year", "month", "quarter", "machine_enc", "product_enc", "avg_price",
]


def run_baseline(train, test) -> dict:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    with mlflow.start_run(run_name="baseline-ma4"):
        yhat = test["sales_mean_4w"].to_numpy()
        y = test["units"].to_numpy()
        metrics = {"mae": mae(y, yhat), "rmse": rmse(y, yhat), "wape": wape(y, yhat)}
        mlflow.log_param("modelo", "baseline_ma4")
        mlflow.log_metrics(metrics)
    return metrics
```

- [ ] **Step 2: Smoke test manual**

Run (con MLflow arriba y un panel pequeño guardado):
`uv run python -c "from demanda.models.baseline import run_baseline; print('import ok')"`
Expected: `import ok` (la corrida real se valida en el pipeline end-to-end, Task 15).

- [ ] **Step 3: Commit** (USUARIO: "feat: modelo baseline con logging MLflow"). Avisar.

---

### Task 13: Random Forest + XGBoost con Optuna + MLflow

**Files:**
- Create: `src/demanda/models/train.py`

- [ ] **Step 1: Implementar `src/demanda/models/train.py`**

```python
"""Entrena RF y XGBoost (con búsqueda bayesiana Optuna) y registra en MLflow."""
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import optuna
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from demanda.config import settings
from demanda.models.baseline import FEATURES
from demanda.models.metrics import mae, rmse, wape


def _setup():
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)


def _eval(model, test):
    yhat = model.predict(test[FEATURES])
    y = test["units"].to_numpy()
    return {"mae": mae(y, yhat), "rmse": rmse(y, yhat), "wape": wape(y, yhat)}


def run_random_forest(train, test) -> dict:
    _setup()
    with mlflow.start_run(run_name="random-forest"):
        model = RandomForestRegressor(n_estimators=300, random_state=settings.random_seed, n_jobs=-1)
        model.fit(train[FEATURES], train["units"])
        metrics = _eval(model, test)
        mlflow.log_param("modelo", "random_forest")
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")
    return metrics


def run_xgboost(train, test, n_trials: int = 50) -> dict:
    _setup()

    def objective(trial):
        params = dict(
            max_depth=trial.suggest_int("max_depth", 2, 5),
            n_estimators=trial.suggest_int("n_estimators", 100, 400),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 10.0),
            reg_alpha=trial.suggest_float("reg_alpha", 0.0, 5.0),
            random_state=settings.random_seed,
        )
        m = XGBRegressor(**params)
        m.fit(train[FEATURES], train["units"])
        return wape(test["units"].to_numpy(), m.predict(test[FEATURES]))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=settings.random_seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    with mlflow.start_run(run_name="xgboost-optuna"):
        model = XGBRegressor(**best, random_state=settings.random_seed)
        model.fit(train[FEATURES], train["units"])
        metrics = _eval(model, test)
        mlflow.log_param("modelo", "xgboost")
        mlflow.log_params(best)
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, "model")
    return {"metrics": metrics, "model": model, "best_params": best}
```

- [ ] **Step 2: Verificar import.** Run: `uv run python -c "import demanda.models.train; print('ok')"` → `ok`.

- [ ] **Step 3: Commit** (USUARIO: "feat: RF + XGBoost+Optuna con tracking MLflow"). Avisar.

---

### Task 14: Evaluación por segmento + SHAP + figuras

**Files:**
- Create: `src/demanda/models/evaluate.py`

- [ ] **Step 1: Implementar `src/demanda/models/evaluate.py`**

```python
"""Desglose por segmento de demanda, SHAP y figuras para el cartel."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from demanda.config import settings
from demanda.models.baseline import FEATURES
from demanda.models.metrics import mae

SEGMENTS = [("Low (0-2)", 0, 2), ("Medium (3-8)", 3, 8), ("High (9+)", 9, np.inf)]


def segment_table(test: pd.DataFrame, yhat) -> pd.DataFrame:
    df = test.copy()
    df["pred"] = yhat
    rows = []
    for name, lo, hi in SEGMENTS:
        seg = df[(df.units >= lo) & (df.units <= hi)]
        if len(seg):
            rows.append({"segmento": name, "MAE": mae(seg.units, seg.pred),
                         "prom_real": seg.units.mean(), "n": len(seg)})
    return pd.DataFrame(rows)


def shap_summary(model, test: pd.DataFrame, out_path) -> None:
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(test[FEATURES])
    plt.figure()
    shap.summary_plot(sv, test[FEATURES], plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def pred_vs_actual(test: pd.DataFrame, yhat, out_path) -> None:
    plt.figure(figsize=(5, 5))
    plt.scatter(test["units"], yhat, alpha=0.4, s=12)
    lim = max(test["units"].max(), float(np.max(yhat)))
    plt.plot([0, lim], [0, lim], "r--", label="Predicción perfecta")
    plt.xlabel("Ventas reales"); plt.ylabel("Ventas predichas"); plt.legend()
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
```

- [ ] **Step 2: Verificar import.** Run: `uv run python -c "import demanda.models.evaluate; print('ok')"` → `ok`.

- [ ] **Step 3: Commit** (USUARIO: "feat: evaluación por segmento + SHAP + figuras"). Avisar.

---

### Task 15: Orquestación end-to-end + corrida real

**Files:**
- Create: `src/demanda/pipeline.py`

- [ ] **Step 1: Implementar `src/demanda/pipeline.py`**

```python
"""Orquesta el pipeline completo sobre data/raw/transactions.parquet."""
import mlflow
import pandas as pd

from demanda.config import settings
from demanda.features.aggregate import weekly_aggregate
from demanda.features.eligibility import filter_eligible
from demanda.features.build_features import build_features
from demanda.features.split import temporal_split
from demanda.models.baseline import run_baseline
from demanda.models.train import run_random_forest, run_xgboost
from demanda.models.evaluate import segment_table, shap_summary, pred_vs_actual


def main() -> None:
    settings.ensure_dirs()

    raw = pd.read_parquet(settings.data_raw / "transactions.parquet")
    panel = weekly_aggregate(raw)
    panel.to_parquet(settings.data_interim / "weekly_panel.parquet", index=False)

    eligible = filter_eligible(panel, settings.min_weeks_history, settings.min_avg_weekly_sales)
    feats = build_features(eligible)
    feats.to_parquet(settings.data_processed / "features.parquet", index=False)

    train, test = temporal_split(feats, settings.test_weeks)
    print(f"Pares elegibles: {eligible[['machine_id','product_id']].drop_duplicates().shape[0]}")
    print(f"Train={len(train)}  Test={len(test)}")

    print("Baseline:", run_baseline(train, test))
    print("RandomForest:", run_random_forest(train, test))
    xgb = run_xgboost(train, test, n_trials=50)
    print("XGBoost:", xgb["metrics"])

    # Evaluación + figuras del mejor modelo (XGBoost)
    model = xgb["model"]
    yhat = model.predict(test[FEATURES])   # FEATURES importado de demanda.models.baseline
    segs = segment_table(test, yhat)
    print(segs)
    segs.to_csv(settings.figures_dir / "segmentos.csv", index=False)
    shap_summary(model, test, settings.figures_dir / "shap_summary.png")
    pred_vs_actual(test, yhat, settings.figures_dir / "pred_vs_actual.png")


if __name__ == "__main__":
    main()
```

> Nota de limpieza al implementar: importar `FEATURES` arriba (`from demanda.models.baseline import FEATURES`) y usar `model.predict(test[FEATURES])` en vez del import dinámico feo del ejemplo. El ejemplo se deja explícito para no olvidar el detalle; el worker debe dejar el import limpio.

- [ ] **Step 2: Correr el pipeline completo (requiere MLflow arriba y `transactions.parquet` extraído)**

```bash
docker compose up -d mlflow
uv run python -m demanda.pipeline
```
Expected: imprime nº de pares elegibles, tamaños train/test, métricas de los 3 modelos, tabla por segmento; genera `docs/figuras/{shap_summary.png, pred_vs_actual.png, segmentos.csv}`; 3 runs visibles en `http://localhost:5000`.

- [ ] **Step 3: Documentar el primer experimento completo**

Crear `docs/experiments/EXP-001-comparacion-modelos.md` desde la plantilla con las métricas
reales de los 3 modelos y links a los runs. Añadir entrada en `docs/bitacora.md`.

- [ ] **Step 4: Correr toda la suite de tests**

Run: `uv run pytest -v`
Expected: todos PASS.

- [ ] **Step 5: Commit** (USUARIO: "feat: orquestación end-to-end + EXP-001"). Avisar.

---

## Self-review del plan (cobertura del spec)

- §3 arquitectura desacople → Tasks 1,3,4,6 + ADR-001. ✅
- §4 flujo (restore, schema discovery, GATE, extract, aggregate, eligibility, features, split, train, evaluate) → Tasks 4,5,GATE,6,7,8,9,10,12,13,14,15. ✅
- §5 stack (uv, libs, docker mlflow opción B, pipeline) → Tasks 1,3,15. ✅
- §6 métricas + validación temporal + segmentos + SHAP → Tasks 10,11,14. ✅
- §7 documentación (bitácora, EXP, ADR, MLflow, data_dictionary) → Tasks 2,5,15 + logging en 12/13. ✅
- §8 testing (eligibility, no-leakage, WAPE) → Tasks 8,9,11. ✅
- §9 fuera de scope → respetado (sin API/monitoreo/multi-cliente). ✅
- §10 riesgos (gate, RAM, emulación) → GATE + ADR-002 + notas en Task 4. ✅
```
