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
