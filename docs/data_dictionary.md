# Diccionario de datos

## Esquema real descubierto (SQL Server MonetaServer)
> Se completa en la Task 5 (schema discovery) y se valida en el gate (ADR-002).

| tabla | columna | tipo | descripción | mapea a contrato |
|---|---|---|---|---|

## Contrato normalizado transactions.parquet
(ver plan / spec)

## Features derivadas
| feature | definición | sin fuga |
|---|---|---|
| sales_lag_1 | units[t-1] | sí |
| sales_lag_2 | units[t-2] | sí |
| sales_lag_4 | units[t-4] | sí |
| sales_mean_4w | mean(units[t-4..t-1]) | sí |
| sales_mean_8w | mean(units[t-8..t-1]) | sí |
| sales_std_4w | std(units[t-4..t-1]) | sí |
| week_of_year | semana ISO de t | sí |
| month | mes de t | sí |
| quarter | trimestre de t | sí |
| machine_enc | encoding numérico de machine_id | sí |
| product_enc | encoding numérico de product_id | sí |
| avg_price | precio promedio de la semana t | sí (conocido al planear reabasto) |
