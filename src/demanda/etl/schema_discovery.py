"""Explora el esquema real de MonetaServer y vuelca tablas/columnas a stdout.
Sirve para alimentar docs/data_dictionary.md y el gate de reevaluación (ADR-002).
"""
import pymssql
from demanda.config import settings


def connect():
    return pymssql.connect(
        server=settings.mssql_host,
        port=str(settings.mssql_port),
        user=settings.mssql_user,
        password=settings.mssql_password,
        database=settings.mssql_db,
    )


def main() -> None:
    conn = connect()
    cur = conn.cursor()

    print("=== TABLAS Y CONTEO DE FILAS (aprox) ===")
    cur.execute(
        """
        SELECT t.name AS tabla, p.rows AS filas
        FROM sys.tables t
        JOIN sys.partitions p ON t.object_id = p.object_id AND p.index_id IN (0,1)
        ORDER BY p.rows DESC
        """
    )
    for tabla, filas in cur.fetchall():
        print(f"{filas:>12}  {tabla}")

    print("\n=== COLUMNAS POR TABLA ===")
    cur.execute(
        """
        SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE, IS_NULLABLE
        FROM INFORMATION_SCHEMA.COLUMNS
        ORDER BY TABLE_NAME, ORDINAL_POSITION
        """
    )
    for tabla, col, tipo, nulo in cur.fetchall():
        print(f"{tabla}.{col}  [{tipo}{' NULL' if nulo == 'YES' else ''}]")

    conn.close()


if __name__ == "__main__":
    main()
