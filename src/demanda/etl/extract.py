"""Extrae las ventas de Yakima desde SQL Server al contrato transactions.parquet.

Metodología definida en ADR-002 (gate de reevaluación). Cada fila de
TransactionProduct = una unidad vendida. tx_id = TransactionProduct.Id (PK
única) para preservar las filas-clon ante el dedup aguas abajo. La cantidad NO
es una columna: se modela qty=1 por fila. Producto = TRIM(Barcode). Precio =
SalePrice (precio cobrado con impuesto). Se omite el JOIN a TransactionPayment y
se excluyen las líneas sintéticas de descuento MONETA_COMBODISCOUNT.

Salida: data/raw/transactions.parquet con las 9 columnas del contrato.
"""
import pandas as pd

from demanda.config import settings
from demanda.etl.schema_discovery import connect

CONTRACT_COLS = [
    "tx_id", "ts", "machine_id", "product_id",
    "qty", "unit_price", "unit_cost", "payment_method", "qty_before_sale",
]

# ADR-002: el SQL final acoplado al esquema real de MonetaServer.
QUERY = """
SELECT
    CAST(tp.Id AS varchar(36))        AS tx_id,            -- PK única por fila (preserva filas-clon)
    t.RegistrationDateTime            AS ts,               -- datetime canónico, hora LOCAL
    CAST(t.MachineId AS varchar(36))  AS machine_id,
    LTRIM(RTRIM(tp.Barcode))          AS product_id,       -- llave de producto = Barcode trimmed
    CAST(1 AS int)                    AS qty,              -- 1 fila TransactionProduct = 1 unidad
    tp.SalePrice                      AS unit_price,       -- precio cobrado (con impuesto)
    tp.UnitCost                       AS unit_cost,        -- ceros = costo no cargado (faltante)
    CAST(NULL AS nvarchar(50))        AS payment_method,   -- se omite JOIN a pagos (inflaría filas)
    tp.QuantityBeforeSale             AS qty_before_sale   -- stock previo (informativo, NO venta)
FROM dbo.TransactionProduct AS tp
INNER JOIN dbo.[Transaction] AS t
    ON t.Id = tp.TransactionId
WHERE tp.Barcode <> 'MONETA_COMBODISCOUNT'                 -- excluye 302 líneas sintéticas de descuento
-- Sin filtro por OperatorId/cliente (backup mono-tenant).
-- Sin filtro por QuantityBeforeSale negativo (ruido de inventario; la venta es válida).
-- OPCIONAL para replicar el paper (descarta ~60% de filas):
-- AND t.RegistrationDateTime < '2026-02-01'
"""


def main() -> None:
    settings.ensure_dirs()
    conn = connect()
    df = pd.read_sql(QUERY, conn)
    conn.close()

    # Normalización de tipos al contrato
    df["ts"] = pd.to_datetime(df["ts"])
    for c in ("tx_id", "machine_id", "product_id", "payment_method"):
        df[c] = df[c].astype("string")
    df["qty"] = df["qty"].astype("int64")
    df["qty_before_sale"] = df["qty_before_sale"].astype("int64")
    df = df.reindex(columns=CONTRACT_COLS)

    out = settings.data_raw / "transactions.parquet"
    df.to_parquet(out, index=False)
    print(f">> Escrito {out}")
    print(f"   filas={len(df):,}  máquinas={df.machine_id.nunique()}  productos={df.product_id.nunique()}")
    print(f"   rango fechas: {df.ts.min()} .. {df.ts.max()}")


if __name__ == "__main__":
    main()
