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
