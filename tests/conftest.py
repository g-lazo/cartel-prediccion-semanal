import pandas as pd
import pytest


@pytest.fixture
def raw_transactions():
    # 2 transacciones misma semana/maquina/producto + 1 duplicada por pago
    rows = [
        # tx_id, ts, machine, product, qty, price, cost, pay, qty_before
        ("t1", "2025-05-06 10:00", "M1", "P1", 2, 1.50, 0.8, "cash", 10),
        ("t2", "2025-05-07 11:00", "M1", "P1", 1, 1.50, 0.8, "card", 8),
        ("t2", "2025-05-07 11:00", "M1", "P1", 1, 1.50, 0.8, "cash", 8),  # dup por JOIN pagos
        ("t3", "2025-05-13 09:00", "M1", "P1", 3, 1.50, 0.8, "card", 7),
    ]
    df = pd.DataFrame(rows, columns=[
        "tx_id", "ts", "machine_id", "product_id", "qty",
        "unit_price", "unit_cost", "payment_method", "qty_before_sale",
    ])
    df["ts"] = pd.to_datetime(df["ts"])
    return df
