import pandas as pd
from demanda.features.aggregate import weekly_aggregate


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
