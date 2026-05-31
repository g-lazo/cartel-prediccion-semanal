# Diccionario de datos

## Esquema real descubierto (SQL Server MonetaServer)
> Validado en el gate (ADR-002). Dump completo en docs/_schema_dump.txt.

La venta NO está en una tabla "transacciones": está en `TransactionProduct`
(line items), con el header en `Transaction`. Una transacción tiene N productos;
N unidades del mismo producto = N filas clon.

| tabla | columna real | tipo | descripción | mapea a contrato |
|---|---|---|---|---|
| TransactionProduct | Id | uniqueidentifier | PK por línea = por unidad vendida | tx_id |
| Transaction | RegistrationDateTime | datetime2 | fecha-hora de la venta (hora local) | ts |
| Transaction | MachineId | uniqueidentifier | máquina (INNER JOIN por TransactionId) | machine_id |
| TransactionProduct | Barcode | nvarchar | código de barras (TRIM); 0 nulls, 1,164 distintos | product_id |
| (literal) | 1 | int | no hay columna de cantidad; 1 fila = 1 unidad | qty |
| TransactionProduct | SalePrice | float | precio cobrado con impuesto (99.85% match con pago) | unit_price |
| TransactionProduct | UnitCost | float | costo unitario (2.68% en 0 = faltante) | unit_cost |
| (literal) | NULL | - | se omite JOIN a TransactionPayment | payment_method |
| TransactionProduct | QuantityBeforeSale | int | stock previo (informativo, NUNCA es venta) | qty_before_sale |

Exclusión obligatoria: `Barcode = 'MONETA_COMBODISCOUNT'` (302 líneas sintéticas
de descuento, SalePrice=0). Sin filtro de cliente (mono-tenant) ni de fechas.
Tablas NO usadas para demanda: TransactionPayment (inflaría filas), Product /
MarketProduct (TransactionProduct ya trae Barcode/Name/precio por línea).

## Contrato normalizado transactions.parquet

9 columnas: tx_id (string), ts (datetime), machine_id (string), product_id
(string), qty (int=1), unit_price (float), unit_cost (float), payment_method
(string, NULL), qty_before_sale (int). Una fila por unidad vendida (~305,201
filas tras exclusión). Ver ADR-002 para justificación de cada decisión.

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
