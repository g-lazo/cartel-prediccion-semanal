# ADR-001 - Desacople extracción SQL Server / pipeline sobre Parquet

- Fecha: 2026-05-30
- Estado: Aceptado

## Contexto
El backup .bak (~2.5 GB) requiere SQL Server, que no corre nativo en ARM (M3) y
consume RAM escasa (Docker ~3.8 GB). El pipeline ML debe correr muchas veces.

## Decisión
Tratar SQL Server como paso de extracción ÚNICO. Extraer a data/raw/transactions.parquet
bajo un contrato fijo. Todo lo repetible (agregación, features, modelos) corre sobre Parquet.

## Alternativas consideradas
- Pipeline conectado a SQL Server en cada corrida: lento, frágil, pesado en RAM.
- Mantener todo en SQL: complica reproducibilidad y versionado.

## Consecuencias
- El pipeline es rápido y reproducible sin SQL Server arriba.
- extract.py es el único punto acoplado al esquema real; su query se define tras el gate.
