"""Restaura el .bak de Yakima en SQL Server vía pymssql.

Azure SQL Edge (imagen arm64 usada en Docker) NO incluye `sqlcmd`, así que la
restauración se hace con pymssql (ya es dependencia del proyecto). Conecta a la
base `master`, lee RESTORE FILELISTONLY para descubrir los nombres lógicos reales
del backup, y restaura moviendo cada archivo a /var/opt/mssql/data.

Uso: levantar el contenedor y correr
    docker compose --profile extract up -d mssql
    uv run python scripts/restore.py
"""
import time

import pymssql

from demanda.config import settings

BAK = "/var/opt/mssql/backup/MonetaServer-YakimaVending202605291039.bak"


def connect_master(retries: int = 40, delay: int = 4):
    """Conecta a master con reintentos (SQL Edge tarda en aceptar conexiones)."""
    last = None
    for i in range(retries):
        try:
            conn = pymssql.connect(
                server=settings.mssql_host,
                port=str(settings.mssql_port),
                user=settings.mssql_user,
                password=settings.mssql_password,
                database="master",
                login_timeout=5,
                timeout=1200,
            )
            conn.autocommit(True)  # RESTORE no puede correr dentro de una transacción
            return conn
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  esperando SQL Server... ({i + 1}/{retries})")
            time.sleep(delay)
    raise SystemExit(f"No se pudo conectar a SQL Server: {last}")


def main() -> None:
    conn = connect_master()
    cur = conn.cursor()

    print(">> RESTORE FILELISTONLY")
    cur.execute(f"RESTORE FILELISTONLY FROM DISK = N'{BAK}'")
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    li, ti = cols.index("LogicalName"), cols.index("Type")

    moves = []
    db = settings.mssql_db
    for row in rows:
        logical, ftype = row[li], row[ti]  # Type: 'D' data, 'L' log, 'F' fulltext
        ext = {"D": "mdf", "L": "ldf"}.get(ftype, "ndf")
        target = f"/var/opt/mssql/data/{db}_{logical}.{ext}"
        moves.append(f"MOVE N'{logical}' TO N'{target}'")
        print(f"   {logical}  (type={ftype}) -> {target}")

    move_clause = ", ".join(moves)
    sql = f"RESTORE DATABASE [{db}] FROM DISK = N'{BAK}' WITH {move_clause}, REPLACE, RECOVERY"
    print(">> RESTORE DATABASE (puede tardar varios minutos)...")
    cur.execute(sql)
    # Consumir result sets informativos del restore
    try:
        while cur.nextset():
            pass
    except Exception:  # noqa: BLE001
        pass

    cur.execute("SELECT name FROM sys.databases ORDER BY name")
    dbs = [r[0] for r in cur.fetchall()]
    print(">> Restore completado. Bases de datos:", dbs)
    if db not in dbs:
        raise SystemExit(f"ERROR: '{db}' no aparece tras el restore")
    conn.close()


if __name__ == "__main__":
    main()
