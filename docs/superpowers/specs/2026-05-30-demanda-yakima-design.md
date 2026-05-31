# Diseño — Predicción de demanda semanal Yakima (XGBoost)

**Fecha:** 2026-05-30
**Autor:** equipo Moneta Market
**Estado:** Aprobado (pendiente revisión final del spec por el usuario)
**Deadline revisión de resultados:** viernes 2026-06-05

---

## 1. Contexto y objetivo

Construir un sistema reproducible de predicción de **demanda semanal por (máquina × producto)**
para el cliente Yakima de Moneta Market, **inspirado** en el paper de referencia
(`articulo-marco-machine-learning.pdf`) pero sin obligación de igualar sus números exactos.

El entregable es el **experimento corriendo y completamente documentado** para luego
construir un cartel de congreso de matemáticas. No incluye el cartel (LaTeX) en este scope.

**Objetivo científico:** pipeline inspirado en el paper — metodología guía, libertad para
adaptar. Se busca coherencia metodológica y reproducibilidad, no replicar WAPE=38.0% al decimal.

### Restricciones del entorno
- Mac Apple M3 (arm64), 8 GB RAM, Docker limitado a ~3.8 GB.
- Imagen oficial `mssql/server` no corre nativa en ARM → emulación amd64 o `azure-sql-edge`.
- uv 0.10.4 y Docker 29 ya instalados.
- Idioma de toda la documentación: **español**.

---

## 2. Fuente de datos

- Backup SQL Server: `MonetaServer-YakimaVending202605291039.bak` (~2.5 GB), ubicado en el
  directorio padre del repo. **Nunca se versiona en git.**
- Según el paper: ~117,776 transacciones, 52 máquinas, 845 productos, 6-may-2025 a 29-ene-2026.
- Campos lógicos esperados: id transacción, fecha/hora, máquina, producto, precio, costo
  unitario, método de pago, `quantity_before_sale`.
- **Importante:** estos son campos *lógicos* del paper. El esquema real de `MonetaServer`
  puede diferir. Ver gate de reevaluación (§4).

---

## 3. Arquitectura — desacople extracción / pipeline

```
[.bak 2.5GB] --(Docker SQL Server, 1 sola vez)--> [Parquet raw]
                                                       |
              [pipeline uv: agregación -> filtro -> features -> modelos]
                                                       |
                          [MLflow: params / métricas / artefactos / SHAP]
                                                       |
                    [docs/figuras + bitácora + EXP cards  ->  cartel]
```

SQL Server es un paso de **extracción único** (pesado, emulado). Todo lo repetible corre
sobre Parquet — ligero y rápido en M3/8GB, sin volver a tocar SQL Server.

### Estructura del repo

```
demanda-yakima/
├── README.md   pyproject.toml   uv.lock   .python-version
├── .gitignore                       (excluye *.bak, data/, mlruns/)
├── docker-compose.yml               (servicios: mssql[perfil extract], mlflow, pipeline)
├── Dockerfile                       (imagen uv para el pipeline)
├── .env.example
├── data/{raw,interim,processed}/    (gitignored)
├── src/demanda/
│   ├── config.py                    (paths + params; pydantic-settings)
│   ├── etl/{extract.py, schema_discovery.py}
│   ├── features/{aggregate.py, eligibility.py, build_features.py}
│   ├── models/{baseline.py, train.py, evaluate.py}
│   └── pipeline.py                  (orquesta end-to-end)
├── docs/
│   ├── bitacora.md                  (diario fechado, append-only)
│   ├── experiments/EXP-XXX.md       (1 ficha por experimento)
│   ├── adr/ADR-XXX.md               (decisiones de diseño)
│   ├── data_dictionary.md           (esquema descubierto + features)
│   └── figuras/                     (plots exportados, listos para LaTeX)
├── tests/                           (eligibility, no-leakage, WAPE)
└── scripts/restore_bak.sh
```

---

## 4. Flujo del pipeline

1. **Restore** (Docker, 1 vez) → DB restaurada en SQL Server.
2. **Schema discovery** → mapear tablas reales de `MonetaServer` a los campos lógicos del paper.
3. **GATE de reevaluación de metodología** *(checkpoint humano obligatorio)* — antes de congelar
   features y filtro de elegibilidad, revisar contra el esquema real:
   - ¿Cómo se modela realmente una venta? ¿Una fila = una unidad o trae cantidad?
   - ¿Qué es exactamente `quantity_before_sale`? ¿Hay devoluciones/anulaciones/recargas?
   - ¿La base es multi-tenant? ¿Cómo se aísla al cliente Yakima?
   - ¿Los duplicados por JOIN de pagos existen aquí? ¿Cómo deduplicar correctamente?
   - ¿Las fechas/zonas horarias son consistentes para agregación semanal ISO?
   Resultado: un **ADR** que confirma o corrige la metodología antes de continuar.
4. **Extract** → `data/raw/transactions.parquet`.
5. **Aggregate + clean** → dedup, manejo de negativos, agrupar por (semana ISO × máquina ×
   producto) sumando unidades vendidas.
6. **Eligibility filter** → conservar pares con ≥8 semanas de historial Y ≥3 ventas/sem promedio
   (umbrales revisables tras el gate).
7. **Build features** → `sales_lag_1/2/4`, `sales_mean_4w/8w`, `sales_std_4w`, week/month/quarter,
   machine/product encoded, `avg_price`. Sin fuga de información (solo pasado disponible).
8. **Temporal split** → primeras N semanas train / últimas 8 test (sin shuffle).
9. **Train + track** → Baseline (MA 4w), Random Forest, XGBoost+Optuna. Cada modelo = 1 run MLflow.
10. **Evaluate** → MAE / RMSE / WAPE global + por segmento (Low 0-2 / Med 3-8 / High 9+) + SHAP.
    Figuras exportadas a `docs/figuras/`.

---

## 5. Stack tecnológico

- **uv** + `pyproject.toml`, Python 3.12, `uv.lock` pinneado.
- Librerías: pandas, pyarrow, scikit-learn, xgboost, optuna, shap, matplotlib, mlflow,
  pydantic-settings, pymssql.
- **Docker** (docker-compose):
  - `mssql` — perfil `extract`, solo para restaurar y extraer (azure-sql-edge o mssql/server amd64).
  - `mlflow` — tracking server con **imagen propia mínima** (Dockerfile de 3 líneas:
    `FROM python:3.12-slim` + `pip install mlflow==<misma versión que el pipeline>`).
    Se pinea la **misma versión de MLflow en server y cliente** (objetivo ~3.1.x) para evitar
    el version skew cliente/servidor. Comando del server:
    `mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination /mlflow/artifacts --host 0.0.0.0 --port 5000`.
    Backend store = SQLite en volumen; artefactos servidos por el server (proxy), persistidos en volumen.
    UI en `localhost:5000`.
  - `pipeline` — corre el pipeline uv con `MLFLOW_TRACKING_URI=http://mlflow:5000`.
- Reproducibilidad: seeds fijas, ejecución vía `uv run python -m demanda.pipeline` o `Makefile`.

---

## 6. Métricas y validación

- **WAPE** como métrica principal (robusta a ceros; mejor que MAPE bajo zero-inflation).
- MAE y RMSE como complementarias.
- Validación **temporal** (no aleatoria) para respetar la secuencia y evitar fuga del futuro.
- Desglose de error por segmento de demanda.
- SHAP para interpretabilidad (validar que el pasado reciente domina la señal).

---

## 7. Estrategia de documentación (prioridad del proyecto)

- **`bitacora.md`** — entradas fechadas, append-only: *qué hice / por qué / resultado /
  siguiente paso* + link al run de MLflow. Narrativa cronológica = material directo del cartel.
- **`experiments/EXP-XXX.md`** — una ficha por experimento: hipótesis, config, link run MLflow,
  tabla de métricas, figuras, conclusión. Con plantilla.
- **`adr/ADR-XXX.md`** — decisiones de diseño: Parquet intermedio, modelo global, WAPE,
  umbrales de filtro, sql-edge vs emulación, resultado del gate de reevaluación. Con plantilla.
- **MLflow** — fuente de verdad cuantitativa: cada corrida con params/métricas/artefactos/SHAP.
- **`data_dictionary.md`** — esquema real descubierto + definición de cada feature.
- Commits granulares estilo Conventional Commits; cada experimento su commit citando EXP/ADR.
- Todo en español.

---

## 8. Testing

Ligero dado el deadline, enfocado en lo que rompe silenciosamente:
- Filtro de elegibilidad (umbrales correctos).
- Construcción de features sin fuga de información (lags/rollings solo miran al pasado).
- Cálculo de WAPE.

---

## 9. Fuera de scope (= "trabajo futuro" del cartel)

- API de servicio (FastAPI).
- Monitoreo (Prometheus / Grafana).
- Multi-cliente.
- Integración de datos de inventario / eventos de desabasto.
- Intervalos de confianza / buffer de seguridad.
- El documento LaTeX del cartel (posterior al viernes).

---

## 10. Riesgos

| Riesgo | Mitigación |
|---|---|
| Esquema real ≠ campos del paper | Gate de reevaluación (§4) antes de congelar metodología. |
| RAM insuficiente para restaurar .bak | Subir Docker a ~6GB temporal; azure-sql-edge ligero; fallback emulación. |
| Emulación amd64 lenta | Extracción es paso único; el pipeline corre sobre Parquet. |
| Pocas semanas de historial | Modelo global comparte señal entre máquinas (como en el paper). |
| Deadline 6 días | Scope acotado, serving fuera, paper como blueprint. |
