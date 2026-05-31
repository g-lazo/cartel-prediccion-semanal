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
