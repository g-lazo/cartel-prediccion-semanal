# Bitácora del proyecto - Demanda Yakima

Diario fechado, append-only. Una entrada por sesión de trabajo o hito.
Formato por entrada: qué hice / por qué / resultado / siguiente paso / run MLflow.

---

## 2026-05-30 - Arranque

- Qué: Diseño aprobado, spec y plan escritos, repo inicializado.
- Por qué: Definir alcance reproducible antes de codificar.
- Resultado: Spec en docs/superpowers/specs/, plan en docs/superpowers/plans/.
- Siguiente: Levantar infra Docker (MLflow + SQL Server) y extraer datos.
- MLflow run: N/A.

## 2026-05-30 - Infra + pipeline de código

- Qué: Scaffold uv + config; MLflow dockerizado (imagen propia pin 3.1.4, puerto
  host 5001 porque AirPlay ocupa el 5000); pipeline de features con TDD
  (agregación+dedup, filtro elegibilidad, features sin fuga, split temporal),
  métricas MAE/RMSE/WAPE, modelos (baseline, RF, XGBoost+Optuna), evaluación
  SHAP. 9/9 tests verdes.
- Por qué: Construir el pipeline repetible antes de tocar los datos reales.
- Resultado: código completo e importable; tests verdes. Bug latente atrapado:
  el rolling de features se hacía across-grupos; corregido con transform por par
  + test multi-serie.
- Siguiente: restaurar backup y cerrar el gate de metodología.
- MLflow run: N/A (sin datos aún).

## 2026-05-30 - Restore + gate de metodología (ADR-002)

- Qué: Restaurado el .bak (2.5 GB) en Azure SQL Edge arm64 (vía pymssql, porque
  SQL Edge no trae sqlcmd). Schema discovery + workflow de 12 agentes (6
  perfiladores paralelos + síntesis + 5 verificadores adversariales) para definir
  la extracción contra el esquema real.
- Por qué: El esquema real difiere del paper (venta = TransactionProduct line
  item, sin columna de cantidad ni ProductId). Evitar suposiciones erróneas.
- Resultado: ADR-002. Decisiones clave verificadas con datos: 1 fila = 1 unidad
  (qty=1), tx_id=TransactionProduct.Id (PK única, preserva clones),
  product_id=TRIM(Barcode), unit_price=SalePrice (99.85% match con pago), sin
  filtro de cliente (mono-tenant), sin JOIN de pagos, excluir MONETA_COMBODISCOUNT.
  Verificación adversarial: 4/5 lentes OK; 1 real (manejo temporal) - el bug de
  frontera año-ISO NO aplica (anclamos al lunes-fecha); reloj no-uniforme entre
  máquinas documentado como limitación. Endurecido aggregate.py (dedup por PK) +
  2 tests de regresión.
- Siguiente: correr pipeline end-to-end y documentar EXP-001.
- MLflow run: N/A.

## 2026-05-30 - EXP-001: primera corrida completa

- Qué: extract a Parquet (305,201 filas, 56 máquinas, 1,163 productos) + pipeline
  end-to-end. 1,140 pares elegibles, train 14,569 / test 7,413.
- Por qué: Validar la metodología con resultados reales.
- Resultado: XGBoost gana (WAPE 39.00%, MAE 2.097) vs baseline 39.79% y RF 40.07%.
  En rango del paper (38%). SHAP: domina sales_mean_4w > sales_lag_1 (el paper
  tenía lag_1). Detalle previo: .env apuntaba a :5000 (AirPlay, daba 403);
  corregido a :5001. Figuras en docs/figuras/. 3 runs en MLflow exp 1.
- Siguiente: experimentos EXP-002+ (cobertura del filtro, recorte periodo paper,
  excluir semanas rampa). Empezar el cartel (LaTeX) con estas figuras.
- MLflow run: experimento 1 (baseline-ma4, random-forest, xgboost-optuna).
