# Data provenance

## Assessed source (independent, real)

**Tashkent Republican Stock Exchange (UZSE), https://www.uzse.uz** - page `Итоги торгов по дням`
of each security (`/isu_infos/STK?isu_cd=<ISIN>`). The instructor confirmed in a message that stock
exchanges are acceptable sources because the page content is generated dynamically.

| Ticker | ISIN | Issuer | Currency |
|---|---|---|---|
| URTS | UZ7043200003 | O'zbekiston respublika tovar-xomashyo birjasi AJ | UZS |
| AGBA | UZ7001560000 | Agrobank ATB (ordinary shares; the preferred shares AGBAP have another ISIN and are not used) | UZS |

* **One row** = one security on one trading day. `sales_units` = shares traded that day
  (column "Кол-во ЦБ"); the exchange's own daily total, an exact integer.
* **price_start** = the previous trading day's closing price (known when the day opens). For the
  first row it is that day's close minus the change printed on the same row.
* **Historical dates versus capture date.** The window is the last three calendar months up to yesterday
  (Tashkent time). The collector computes it from the clock when it starts, types the dates into the page's form
  and stores them in `manifest.json` (`requested_window`); a replay reuses the stored dates and never reads the
  clock. Trading dates come from UZSE's own dated daily results. The capture time of the live run is stored in
  `collected_at_tashkent` of every manifest and database row. The forecast origin is the data cutoff (the end
  of the last observed day). The two pilot pages cover 24 Aug - 20 Nov 2026.
* **Missing by design:** rating and review count (the exchange has none) stay missing.
* **Calendar.** UZSE dates are Tashkent calendar days (UTC+05:00). Weekend = Saturday and Sunday.
  Official non-working weekdays used (`config/project.json`, verified through 31 Dec 2026): 31 Aug (additional
  day off by presidential decree), 1 Sep (Independence Day), 1 Oct (Teachers' and Mentors' Day), 8 Dec
  (Constitution Day), 31 Dec (day moved from Saturday 12 Dec). Sources: kun.uz on the decree, calend.ru and
  spot.uz for the statutory holidays (URLs in REPORT.md References). Saturday 12 Dec 2026 is a transferred
  working day for five-day-week employees; this calendar still treats every Saturday and Sunday as closed.
  Non-trading days are absent from the source, so `is_weekend` and `is_holiday` are 0 on every
  observed row (see `outputs/calendar_audit.csv`).
* **Attribution:** Source: Tashkent Republican Stock Exchange (UZSE), https://www.uzse.uz.
  Only public, aggregated daily statistics are collected; no login, no CAPTCHA, no personal data.
  The XLSX export button is not used.

## Pilot evidence

`pilot/urts_manual_save_2026-11-21.html` and `pilot/agba_manual_save_2026-11-21.html` are pages saved
by hand from a normal browser on 21 Nov 2026 during source qualification. They are **not** the
assessed collection. They serve as reconnaissance evidence (page structure, field mapping, the page's
own period totals) and as offline fixtures for `tests/test_uzse.py`.

## Assessed collection

`python scripts/run_uzse.py` runs Playwright against the live pages and writes
`outputs/raw/run_<timestamp>/` (HTML captures + `manifest.json` with SHA-256 and collection times).
`--replay-manifest` rebuilds every table from those files without a browser.

## Teaching fixture

`site/` and `scripts/generate_fixture.py` (synthetic data of the course template) are **not** the
assessed source. They are used only by the template's public tests.
