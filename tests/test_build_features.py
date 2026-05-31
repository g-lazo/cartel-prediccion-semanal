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
    for c in ["sales_lag_1", "sales_lag_2", "sales_lag_4", "sales_mean_4w",
              "sales_mean_8w", "sales_std_4w", "week_of_year", "month",
              "quarter", "machine_enc", "product_enc", "avg_price"]:
        assert c in feats.columns


def test_first_rows_have_nan_lags_dropped():
    feats = build_features(_series())
    assert feats["sales_lag_4"].isna().sum() == 0


def test_rolling_does_not_leak_across_pairs():
    # Dos series con magnitudes muy distintas, mismas semanas. La media móvil de una
    # NO debe contaminarse con la otra.
    rows = []
    for i in range(8):
        wk = pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i)
        rows.append((wk, "M1", "P1", 10, 1.0))
        rows.append((wk, "M1", "P2", 100, 1.0))
    panel = pd.DataFrame(rows, columns=["week_start", "machine_id", "product_id", "units", "avg_price"])
    feats = build_features(panel)
    p1 = feats[feats.product_id == "P1"]
    p2 = feats[feats.product_id == "P2"]
    assert (p1["sales_mean_4w"] == 10).all()
    assert (p2["sales_mean_4w"] == 100).all()
