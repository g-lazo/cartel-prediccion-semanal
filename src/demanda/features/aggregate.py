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
