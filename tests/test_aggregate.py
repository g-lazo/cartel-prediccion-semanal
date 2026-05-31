import pandas as pd
from demanda.features.aggregate import weekly_aggregate


def _rows(tuples):
    df = pd.DataFrame(tuples, columns=[
        "tx_id", "ts", "machine_id", "product_id", "qty",
        "unit_price", "unit_cost", "payment_method", "qty_before_sale",
    ])
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def test_dedup_and_weekly_sum(raw_transactions):
    out = weekly_aggregate(raw_transactions)
    # t2 duplicada por pago no debe contar dos veces -> semana 1 = 2 + 1 = 3 unidades
    wk1 = out[(out.week_start == pd.Timestamp("2025-05-05")) &
              (out.machine_id == "M1") & (out.product_id == "P1")]
    assert wk1["units"].iloc[0] == 3
    # semana 2 (lunes 2025-05-12) = 3 unidades
    wk2 = out[out.week_start == pd.Timestamp("2025-05-12")]
    assert wk2["units"].iloc[0] == 3
    assert set(out.columns) == {"week_start", "machine_id", "product_id", "units", "avg_price"}


def test_clones_preserved_distinct_txid():
    # ADR-002: dos unidades del mismo producto en la misma tx son filas-clon con
    # tx_id distinto (= TransactionProduct.Id). Deben contar como 2, no colapsar a 1.
    df = _rows([
        ("u1", "2025-05-06 10:00", "M1", "P1", 1, 1.5, 0.8, None, 10),
        ("u2", "2025-05-06 10:00", "M1", "P1", 1, 1.5, 0.8, None, 10),  # clon, otro tx_id
        ("u3", "2025-05-06 10:00", "M1", "P1", 1, 1.5, 0.8, None, 10),  # clon, otro tx_id
    ])
    out = weekly_aggregate(df)
    assert out["units"].iloc[0] == 3  # tres unidades reales, no colapsadas


def test_iso_year_boundary_same_week():
    # Frontera de año ISO: 2025-12-31 (mié) y 2026-01-01 (jue) pertenecen a la misma
    # semana ISO, cuyo lunes es 2025-12-29. Deben agregarse al mismo week_start.
    df = _rows([
        ("a", "2025-12-31 09:00", "M1", "P1", 1, 1.0, 0.5, None, 5),
        ("b", "2026-01-01 09:00", "M1", "P1", 1, 1.0, 0.5, None, 5),
    ])
    out = weekly_aggregate(df)
    assert len(out) == 1
    assert out["week_start"].iloc[0] == pd.Timestamp("2025-12-29")
    assert out["units"].iloc[0] == 2
