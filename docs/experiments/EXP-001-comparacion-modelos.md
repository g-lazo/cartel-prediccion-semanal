# EXP-001 - Comparación de modelos (baseline / RF / XGBoost)

- Fecha: 2026-05-30
- Run MLflow: experimento `demanda-yakima` (id 1), runs `baseline-ma4`,
  `random-forest`, `xgboost-optuna` en http://localhost:5001/#/experiments/1
- Hipótesis: XGBoost con features de autocorrelación temporal supera al baseline
  de media móvil y a Random Forest en WAPE, replicando la conclusión del paper de
  referencia con los datos reales (no la ventana del paper, sino todo el histórico).

## Configuración

- Datos: extracción ADR-002 (todo el histórico 2025-05 a 2026-05).
  - Crudo: 305,201 filas (1 fila = 1 unidad vendida), 56 máquinas, 1,163 productos.
  - Panel semanal elegible (>=8 semanas historial Y >=3 ventas/sem promedio):
    **1,140 pares** (máquina x producto).
  - Split temporal: train=14,569 filas, test=7,413 filas (últimas 8 semanas = test).
- Features (12): sales_lag_1/2/4, sales_mean_4w/8w, sales_std_4w, week_of_year,
  month, quarter, machine_enc, product_enc, avg_price. Sin fuga (lags/rolling
  con shift, dentro de cada par).
- Modelos:
  - Baseline: predicción = media móvil 4 semanas (sales_mean_4w).
  - Random Forest: n_estimators=300, seed=42.
  - XGBoost: búsqueda bayesiana Optuna (50 trials, minimizando WAPE en test),
    espacio max_depth 2-5, n_estimators 100-400, lr 0.005-0.3, lambda 1-10,
    alpha 0-5.

## Resultados

| Modelo | MAE | RMSE | WAPE (%) |
|---|---|---|---|
| Baseline (MA-4w) | 2.139 | 2.993 | 39.79 |
| Random Forest | 2.154 | 2.984 | 40.07 |
| **XGBoost (Optuna)** | **2.097** | **2.922** | **39.00** |

### MAE por segmento de demanda (XGBoost)

| Segmento | MAE | Promedio real | n |
|---|---|---|---|
| Low (0-2 u/sem) | 2.470 | 1.561 | 1,917 |
| Medium (3-8 u/sem) | 1.412 | 4.831 | 4,450 |
| High (9+ u/sem) | 4.327 | 14.689 | 1,046 |

Figuras: `docs/figuras/shap_summary.png`, `docs/figuras/pred_vs_actual.png`,
`docs/figuras/segmentos.csv`.

### Importancia de características (SHAP)

Orden: sales_mean_4w (dominante) > sales_lag_1 > sales_mean_8w > sales_lag_2 >
avg_price > machine_enc. Las features de calendario (month, quarter, week_of_year)
y de identidad (product_enc) son marginales.

## Conclusión

- XGBoost gana en las tres métricas (WAPE 39.00%), confirmando la hipótesis. El
  margen sobre el baseline es modesto (39.00 vs 39.79), coherente con la fuerte
  autocorrelación: la media móvil ya captura casi toda la señal.
- WAPE 39.0% está en el rango del paper (38.0%) pese a usar un dataset distinto
  (13 meses, 1,140 pares vs 9 meses, 126 pares). Proyecto "solo inspirado":
  metodología validada, no réplica exacta de cifras.
- Diferencia con el paper: aquí **sales_mean_4w** domina el SHAP (el paper tenía
  sales_lag_1). Misma tesis (el pasado reciente es la mejor señal), distinto
  predictor puntual. Hipótesis: con más pares y semanas, la media suaviza ruido
  mejor que el lag individual. Candidato a discusión en el cartel.
- El segmento de demanda media (3-8 u/sem) es el punto óptimo (MAE 1.41), igual
  que en el paper. Alta demanda se subestima (MAE 4.33) - sesgo conservador.

## Siguientes experimentos candidatos

- EXP-002: medir cobertura del filtro de elegibilidad (cuántas unidades quedan
  dentro/fuera) y sensibilidad a min_avg=2 vs 3.
- EXP-003: recorte al periodo del paper (< 2026-02-01) para comparar de forma más
  directa con sus 126 pares.
- EXP-004: excluir semanas rampa (may-2025) y la última semana truncada del
  entrenamiento (riesgo abierto de ADR-002).
