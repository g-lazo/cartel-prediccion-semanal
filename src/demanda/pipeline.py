"""Orquesta el pipeline completo sobre data/raw/transactions.parquet."""
import pandas as pd

from demanda.config import settings
from demanda.features.aggregate import weekly_aggregate
from demanda.features.eligibility import filter_eligible
from demanda.features.build_features import build_features
from demanda.features.split import temporal_split
from demanda.models.baseline import FEATURES, run_baseline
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
    n_pairs = eligible[["machine_id", "product_id"]].drop_duplicates().shape[0]
    print(f"Pares elegibles: {n_pairs}")
    print(f"Train={len(train)}  Test={len(test)}")

    print("Baseline:", run_baseline(train, test))
    print("RandomForest:", run_random_forest(train, test))
    xgb = run_xgboost(train, test, n_trials=50)
    print("XGBoost:", xgb["metrics"])

    # Evaluación + figuras del mejor modelo (XGBoost)
    model = xgb["model"]
    yhat = model.predict(test[FEATURES])
    segs = segment_table(test, yhat)
    print(segs)
    segs.to_csv(settings.figures_dir / "segmentos.csv", index=False)
    shap_summary(model, test, settings.figures_dir / "shap_summary.png")
    pred_vs_actual(test, yhat, settings.figures_dir / "pred_vs_actual.png")


if __name__ == "__main__":
    main()
