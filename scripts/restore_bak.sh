#!/usr/bin/env bash
set -euo pipefail

BAK="/var/opt/mssql/backup/MonetaServer-YakimaVending202605291039.bak"
DB="${MSSQL_DB:-MonetaServer}"
PWD_SA="${MSSQL_PASSWORD:?define MSSQL_PASSWORD}"

# 1. Leer nombres lógicos de los archivos dentro del backup
echo ">> FILELISTONLY"
docker compose exec -T mssql /opt/mssql-tools/bin/sqlcmd \
  -S localhost -U sa -P "$PWD_SA" -C \
  -Q "RESTORE FILELISTONLY FROM DISK = N'$BAK'"

echo ">> Revisa arriba los LogicalName (data y log) y ajusta MOVE si hace falta."
echo ">> Restaurando como $DB ..."

docker compose exec -T mssql /opt/mssql-tools/bin/sqlcmd \
  -S localhost -U sa -P "$PWD_SA" -C \
  -Q "RESTORE DATABASE [$DB] FROM DISK = N'$BAK' WITH MOVE 'MonetaServer' TO '/var/opt/mssql/data/$DB.mdf', MOVE 'MonetaServer_log' TO '/var/opt/mssql/data/${DB}_log.ldf', REPLACE, RECOVERY"

echo ">> Restore lanzado. Verifica con: SELECT name FROM sys.databases;"
