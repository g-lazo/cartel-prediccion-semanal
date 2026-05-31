"""Dedup + agregación semanal (semana × máquina × producto)."""
import pandas as pd


def weekly_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    # Dedup por tx_id (ADR-002: tx_id = TransactionProduct.Id, PK única por unidad).
    # Cada fila-clon es una unidad real y NO debe colapsarse: por eso el subset es
    # solo tx_id, no (tx_id, product_id, machine_id). Si el subset incluyera product
    # y machine, dos unidades del mismo producto en una tx (que tienen distinto tx_id)
    # seguirían contándose bien, pero ante un cambio futuro de tx_id a Transaction.Id
    # se subcontaría. Dedup por PK es la garantía correcta y es no-op con datos reales.
    d = df.drop_duplicates(subset=["tx_id"]).copy()

    # Lunes ISO de la semana: anclar a la FECHA del lunes (no a (año, semana_ISO)),
    # lo que evita el bug de frontera de año ISO (Dic 29-31 y Ene 1-4 caen en el mismo
    # lunes). Inmune al desajuste DATEPART(YEAR) vs año ISO.
    d["week_start"] = (d["ts"] - pd.to_timedelta(d["ts"].dt.weekday, unit="D")).dt.normalize()

    agg = (
        d.groupby(["week_start", "machine_id", "product_id"], as_index=False)
        .agg(units=("qty", "sum"), avg_price=("unit_price", "mean"))
    )
    return agg
