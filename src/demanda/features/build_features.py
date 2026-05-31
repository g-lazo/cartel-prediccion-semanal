"""Features de autocorrelación temporal + temporales + encodings. Sin fuga."""
import pandas as pd


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["machine_id", "product_id", "week_start"]).copy()
    grp = df.groupby(["machine_id", "product_id"], group_keys=False)["units"]

    df["sales_lag_1"] = grp.shift(1)
    df["sales_lag_2"] = grp.shift(2)
    df["sales_lag_4"] = grp.shift(4)
    # rolling DENTRO de cada grupo; shift(1) antes de la ventana evita fuga del presente
    df["sales_mean_4w"] = grp.transform(lambda s: s.shift(1).rolling(4).mean())
    df["sales_mean_8w"] = grp.transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    df["sales_std_4w"] = grp.transform(lambda s: s.shift(1).rolling(4).std())

    ws = df["week_start"].dt.isocalendar()
    df["week_of_year"] = ws.week.astype(int)
    df["month"] = df["week_start"].dt.month
    df["quarter"] = df["week_start"].dt.quarter

    df["machine_enc"] = df["machine_id"].astype("category").cat.codes
    df["product_enc"] = df["product_id"].astype("category").cat.codes

    df = df.dropna(subset=["sales_lag_4", "sales_mean_4w", "sales_std_4w"]).reset_index(drop=True)
    return df
