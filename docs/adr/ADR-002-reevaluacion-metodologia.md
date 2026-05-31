# ADR-002 - Metodología de extracción del contrato transactions.parquet

- Fecha: 2026-05-30
- Estado: Aceptado

## Contexto

ADR-001 fijó que SQL Server es un paso de extracción ÚNICO hacia
`data/raw/transactions.parquet` y que `extract.py` es el único punto acoplado al
esquema real; su query se define tras el gate de schema discovery. Este ADR
cierra ese gate: define la metodología de extracción concreta que produce el
contrato de 9 columnas (tx_id, ts, machine_id, product_id, qty, unit_price,
unit_cost, payment_method, qty_before_sale) a partir del perfilado real del
backup "YakimaVending".

El esquema real difiere del modelo lógico del paper. La venta NO está en una sola
tabla "transacciones"; está en `TransactionProduct` (line items), con el header
en `Transaction`. El perfilado se hizo con agentes paralelos que ejecutaron
queries read-only contra la base restaurada, y la metodología resultante se
sometió a verificación adversarial (5 lentes que intentaron refutarla).

### Hechos relevantes del perfilado (con números)

1. **Granularidad / cantidad.** `TransactionProduct` (305,503 filas) NO tiene
   columna de cantidad ni `ProductId`. Comprar N unidades del mismo producto en
   una transacción genera N filas CLON. Verificado: 12,693 grupos (tx, producto)
   con repeticiones > 1; máximo 14 filas de un mismo producto en una tx; las
   filas clon comparten `QuantityBeforeSale`, `Price`, `SalePrice` y
   `RegistrationDateTime` idénticos. Por tanto **1 fila = 1 unidad vendida** y las
   unidades semanales son `COUNT(*)` de filas.

2. **`QuantityBeforeSale` es STOCK previo, NO cantidad vendida.** El delta entre
   filas clon consecutivas es 0 en los 14,673 casos verificados; rango global
   -42..77, avg 7.06, con 1,198 negativos (0.392%) por desincronización de
   inventario. Se transporta sólo como atributo informativo.

3. **Llave de producto = `TRIM(Barcode)`.** 0 NULLs, 1,164 barcodes distintos.
   `Name` colapsa SKUs distintos (140 barcodes con varios Name, 109 Name con
   varios barcode) → no se usa como llave.

4. **Mono-cliente.** `Operator` tiene 1 sola fila ('Default Operator'/'Moneta').
   NO se filtra por `OperatorId`: hacerlo borraría 5,561 tx de 5 máquinas con
   `OperatorId` NULL, incluida la insignia 'Yakima Fruit Market' (5,493 tx).

5. **Fechas y volumen.** Rango real 2025-05-06 a 2026-05-29 (~13 meses), más
   amplio que el may-2025..ene-2026 del paper. El corte del paper (< 2026-02-01)
   deja sólo 121,338 de 305,503 filas (~40%). El INNER JOIN
   `TransactionProduct -> Transaction` conserva las 305,503 filas (0 huérfanos).
   Timestamps en HORA LOCAL (pico 18-19h ~7.6%, valle 10-11h ~1%).

6. **Precio.** `SalePrice` es el precio realmente cobrado: coincide con
   `TransactionPayment.Amount` en 99.85% de 205,950 tx (MAE 0.0014), mientras
   `Price` (pre-tax) sólo 60.4%. Existen 302 filas (0.099%) con
   `Barcode='MONETA_COMBODISCOUNT'` / `SalePrice=0` que son líneas sintéticas de
   descuento (no ventas) y se excluyen. `UnitCost` tiene 8,180 ceros (2.68%) =
   costo no cargado (faltante), no costo cero.

7. **Pagos.** Promedio de pagos por tx = 1.0025, máx 2; sólo 557 tx (0.25%) con
   pago partido. Unir `TransactionPayment` duplicaría filas (+0.33%) sin aportar
   nada sobre unidades. `TransactionProduct.Id` es PK única (305,503 distintos).

## Decisión

Construir el contrato a nivel **fila de `TransactionProduct`** (granularidad de
unidad vendida):

| contrato | origen real | razón |
|---|---|---|
| `tx_id` | `CAST(TransactionProduct.Id AS varchar(36))` | PK única por fila; preserva filas-clon ante el dedup aguas abajo |
| `ts` | `Transaction.RegistrationDateTime` | datetime canónico, hora LOCAL, sin conversión TZ |
| `machine_id` | `Transaction.MachineId` (INNER JOIN por TransactionId) | header de la venta |
| `product_id` | `LTRIM(RTRIM(TransactionProduct.Barcode))` | llave limpia; NO Name, NO ProductId (no existe) |
| `qty` | literal `1` | 1 fila = 1 unidad; compras múltiples = filas clon |
| `unit_price` | `TransactionProduct.SalePrice` | precio cobrado (con impuesto), 99.85% match con pago |
| `unit_cost` | `TransactionProduct.UnitCost` | ceros = faltante, a tratar en margen |
| `payment_method` | `NULL` | se omite JOIN a pagos para no inflar filas |
| `qty_before_sale` | `TransactionProduct.QuantityBeforeSale` | atributo informativo de stock; NUNCA medida de venta |

**Filtros:**
- Cliente: **NO** filtrar (mono-tenant; preservar 'Yakima Fruit Market').
- Fechas: **NO** recortar; usar todo el histórico. El corte del paper queda como
  bloque comentado opcional (descartaría ~60% de filas).
- Limpieza mínima obligatoria: excluir `Barcode='MONETA_COMBODISCOUNT'` (302
  filas). NO filtrar por `QuantityBeforeSale` negativo (ruido de inventario; la
  venta es válida).

## Alternativas consideradas

- `tx_id = Transaction.Id`: **descartada**. El `drop_duplicates` aguas abajo
  colapsaría las filas clon (hasta 14/producto) a 1 unidad, subestimando la
  demanda en el 5.91% de tx con productos repetidos (verificado: 305,201 →
  290,528 unidades, -4.8%).
- `qty` desde `QuantityBeforeSale`: descartada (es stock, no venta).
- `product_id` por Name o COALESCE: descartada (colapsa/fragmenta SKUs).
- Filtrar por `OperatorId`: descartada (borraría la máquina insignia).
- JOIN a `TransactionPayment` para `payment_method`: descartada (infla filas sin
  aportar unidades). Si se requiere a futuro, agregarlo colapsando por tx.
- Recortar al periodo del paper: descartada como default (pierde ~184k filas
  buenas); queda documentada como opción de réplica.

## Verificación adversarial (5 lentes)

Cuatro lentes NO refutaron la metodología (severidad baja). Una sí.

- **subconteo-qty — no refutado.** Simulación end-to-end real: extraídas 305,201
  filas (tras excluir 302 descuentos), `weekly_aggregate` con
  `drop_duplicates([tx_id,product_id,machine_id])` dropea 0 filas; unidades
  agregadas == conteo crudo. Observación: el dedup fue diseñado para un mundo con
  `tx_id = Transaction.Id`; es fragilidad latente. **Mitigación aplicada:** dedup
  endurecido a `["tx_id"]` (PK única) + test que verifica unicidad y que no se
  colapsan unidades.
- **llave-producto — no refutado.** `TRIM(Barcode)` es estrictamente menos
  ambigua que Name (4.13% vs 12.63% de filas bajo llaves ambiguas). 10 barcodes
  con fusión genuina (< 1% de filas) quedan como auditoría opcional.
- **contaminacion-cliente — no refutado.** Mono-tenant confirmado. Único matiz:
  la máquina Inactive 'SSS 2' aporta 1 tx (~0.0003%). Opción: filtrar
  `Machine.Status='Active'` (no aplicado por impacto despreciable).
- **precio-calidad — no refutado (severidad ninguna).** `SalePrice` confirmado;
  exclusión de descuentos no introduce sesgo.
- **fechas-fuga — REFUTADO (severidad alta).** Tres sub-hallazgos y su resolución:
  1. *Bug frontera año-ISO*: aplicaría sólo si la semana se derivara como
     `(año_calendario, semana_ISO)`. **No aplica:** `aggregate.py` ancla al
     **lunes-fecha** (`ts - weekday días`), que mapea Dic 29-31 2025 y Ene 1-4
     2026 al mismo lunes 2025-12-29. Se añadió test de regresión.
  2. *Reloj no uniforme entre máquinas*: dato real (algunas máquinas pican a las
     2-3am). Impacto bajo a granularidad semanal (~3.79% de filas cerca de la
     frontera dom/lun). No hay metadata de zona horaria por máquina para
     corregirlo. **Se documenta como limitación conocida.**
  3. *Semanas rampa/truncadas*: may-2025 (240 filas) y la última semana parcial.
     Dirección conservadora (bajan el promedio). **Se documenta**; opción futura
     de exigir mínimo de días/volumen por semana activa.

## Consecuencias

- El Parquet tiene ~305,201 filas (una por unidad vendida), no por transacción.
- `weekly_aggregate` produce el target correcto: `SUM(qty)` = conteo de unidades
  reales por (semana, máquina, producto).
- `payment_method` va NULL por diseño.
- Las cifras NO replican el paper exacto (56 máquinas / 1,164 barcodes / 13 meses
  vs 52 / 845 / 9 meses). El desajuste es por versión/periodo del dataset, no por
  multi-tenant. Documentado como riesgo abierto (proyecto "solo inspirado").
- Limitación temporal documentada: posible reasignación de semana para ~3.79% de
  filas en máquinas con reloj desfasado, sin corrección por falta de metadata TZ.

## Riesgos abiertos

- Desajuste con cifras del paper (filtros no documentados en el paper original).
- Cardinalidad de producto (1,164) > 845 del paper; posibles variantes de barcode
  (otros códigos `MONETA_*` además de COMBODISCOUNT — revisar).
- `unit_cost` 2.68% ceros (tratar como faltante en margen).
- `qty_before_sale` 0.392% negativos (no usar como stock confiable).
- Semanas rampa-up (may-2025) y última semana truncada con baja densidad: afectan
  warmup de lags/rolling y el filtro de elegibilidad.
- Máquina Inactive 'SSS 2' (1 tx) incluida por defecto.
