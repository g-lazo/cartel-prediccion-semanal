import pandas as pd
from demanda.features.eligibility import filter_eligible


def _panel():
    rows = []
    # Par elegible: 10 semanas, promedio 5 unidades
    for i in range(10):
        rows.append((pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i), "M1", "P1", 5, 1.5))
    # Par no elegible: 10 semanas pero promedio 1 unidad
    for i in range(10):
        rows.append((pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i), "M1", "P2", 1, 1.0))
    # Par no elegible: solo 3 semanas de historial
    for i in range(3):
        rows.append((pd.Timestamp("2025-05-05") + pd.Timedelta(weeks=i), "M2", "P1", 9, 2.0))
    return pd.DataFrame(rows, columns=["week_start", "machine_id", "product_id", "units", "avg_price"])


def test_filter_keeps_only_eligible_pairs():
    out = filter_eligible(_panel(), min_weeks=8, min_avg=3.0)
    pairs = set(map(tuple, out[["machine_id", "product_id"]].drop_duplicates().values))
    assert pairs == {("M1", "P1")}
