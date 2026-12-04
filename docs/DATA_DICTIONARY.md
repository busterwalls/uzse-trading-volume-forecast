# Data dictionary and database schema

## Source field mapping (UZSE daily table -> canonical panel)

| Page column ("Итоги торгов по дням") | Raw field (`outputs/raw_daily_table.csv`) | Panel column | Rule |
|---|---|---|---|
| Дата (DD.MM.YYYY) | `trade_date` | `interval_start` / `interval_end` | 00:00 of the day and 00:00 of the next day, Asia/Tashkent |
| Цена закрытия | `close` | `price_start` of the NEXT trading day | previous close, known at the start of the interval |
| Изменение (▲/▼ + number) | `change` | first row's `price_start` = close - change | sign from CSS class `price-up` / `price-down`; checked against consecutive closes |
| Кол-во ЦБ | `units` | `sales_units` | shares traded that day, exact integer |
| Объём торгов | `turnover_uzs` | not modelled | UZS value of the day's trades; used for page reconciliation only |
| header: ticker / ISIN / issuer | `ticker`, `isin` | `product_name`, `product_id` | `product_id` = ISIN |
| - | - | `seller_id` = `UZSE`, `variant` = `share (STK)`, `currency` = `UZS`, `source_kind` = `stock_exchange_daily_summary` | constants per product |
| - | - | `rating_start`, `review_count_start` | missing: the exchange publishes none |
| - | - | `is_weekend`, `is_holiday` | from the calendar in `src/uzse.py`; 0 on every observed trading day |
| page URL after navigation | - | `source_url` | the dated URL actually loaded |
| manifest | - | `raw_path`, `capture_sha256`, `collected_at_tashkent` | evidence link, hash of the HTML file, capture time |

## Validation rules (src/project.py `validate_panel`)

All 18 canonical columns present; text identity and provenance non-blank; `capture_sha256` = 64 lowercase
hex characters; every timestamp carries an offset (naive timestamps are rejected) and is converted to
Asia/Tashkent; prices > 0; rating within 1-5 (missing allowed); review counts non-negative integers
(missing allowed); `sales_units` non-negative integer, never missing; flags within 0-1; no duplicate
`(product_id, interval_start)`; `interval_end` after `interval_start`; no overlaps inside a product;
`product_name`, `seller_id`, `variant`, `currency`, `source_kind` fixed inside a product; at least
`min_intervals` rows per product. Invalid input raises `ValueError`; the input is never modified.

## SQLite schema (SQLAlchemy Core, foreign keys switched on for every connection)

* `products(product_id PK, product_name, seller_id, variant, currency, source_kind)`
* `raw_captures(raw_path PK, sha256 CHECK length = 64, url, collected_at_tashkent)`
* `observations(product_id FK -> products, interval_start, interval_end, price_start, rating_start,
  review_count_start, sales_units, is_weekend, is_holiday, source_kind, raw_path FK -> raw_captures,
  PRIMARY KEY (product_id, interval_start))` with CHECK constraints: `sales_units >= 0`,
  `price_start IS NULL OR price_start > 0`, rating in 1-5 or NULL, review count >= 0 or NULL, flags in
  0-1, `interval_end > interval_start`.
* `audit_events(id PK, event_time, kind, detail)`: alignment exclusions and calendar-audit results.

`store_panel` runs one transaction per batch: identical rows count as `existing`; a changed measurement,
a changed product identity/currency/`source_kind`, an overlapping interval or a capture whose hash or
metadata changed raises `ValueError` and rolls the whole batch back.
