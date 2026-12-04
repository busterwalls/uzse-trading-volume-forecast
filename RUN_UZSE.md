# How to run (UZSE project)

There is no `main.py`. The entry point is `scripts/run_uzse.py`. The scripts find `outputs/` from their own
location, so they work from any working directory (a terminal or an IDE such as PyCharm).

**Cross-platform.** Written to run on Linux, macOS and Windows (live run on Kali Linux 24.11.2026). Paths use `pathlib`, every file is read and written as UTF-8,
the scripts switch the console to UTF-8, and `tzdata` supplies the Asia/Tashkent time zone on Windows. Create the
virtual environment once per machine (do not copy `.venv` between Linux and Windows):

```
python -m venv .venv
.venv\Scripts\activate            # Windows (cmd / PowerShell)
source .venv/bin/activate          # Linux / macOS
```

```
pip install -r requirements.txt
python -m playwright install chromium          # once: downloads the browser Playwright drives

python scripts/generate_fixture.py             # once: recreates site/archive.js (see the note below)
python -m unittest discover -s tests -p "test_*.py" -v     # tests (Playwright and SQLAlchemy needed)

python scripts/run_uzse.py                     # live collection from uzse.uz and everything downstream
python scripts/report_numbers.py               # prints the numbers quoted in REPORT.md
```

**Note on `site/archive.js`.** The LMS refuses archives that contain a `.js` file, so the course's synthetic teaching archive `site/archive.js` is not in the submitted zip. It is unchanged from the course template and `python scripts/generate_fixture.py` recreates it byte for byte; run that command once before the tests (`tests/test_browser.py` and `tests/test_public.py` use it). The UZSE pipeline and all outputs do not depend on it.

Without a browser and without network, from the saved raw evidence:

```
python scripts/run_uzse.py --replay-manifest outputs/raw/run_<timestamp>/manifest.json
```

Then open `notebooks/project.ipynb`, restart the kernel and run all cells (the notebook only reads the saved
evidence and outputs; it never starts the browser).

## Which days are collected

No dates are typed by hand. The script reads the clock (Asia/Tashkent), steps back to yesterday (the last
completed day; a day's row can still change while the exchange is open) and goes three calendar months further
back. Playwright types these two dates into the page's date fields and clicks the search button. The resolved
dates are stored in `outputs/raw/run_*/manifest.json` (`requested_window`); a replay uses them and never reads the
clock. The console prints the window at the start (`window: 23.08.2026 - 23.11.2026 (rolling)`).

Settings live in `config/project.json`, not in the code:

| What | Key |
|---|---|
| securities (ticker -> ISIN), page address | `securities`, `source_url` |
| window: `"mode": "rolling"` with `months`, or `"mode": "fixed"` with `fixed_begin`/`fixed_end` | `window` |
| days off and the date up to which that list was checked | `holidays`, `holidays_verified_through` |
| holdout length, forecast days, changed-price scenario, minimum rows per product | `test_intervals`, `future_intervals`, `changed_price_scenario`, `min_intervals_per_product` |
| browser timeout and retries | `browser` |

One-off overrides: `python scripts/run_uzse.py --months 2` (another length) or
`python scripts/run_uzse.py --begin 24.08.2026 --end 20.11.2026` (one exact window; this reproduces the pilot
numbers that the draft of `REPORT.md` was written from). A rolling window moves with every day, so after your
own run re-print the numbers with `python scripts/report_numbers.py` and update `REPORT.md`.

Browser: Microsoft Edge or Chrome is **not** needed. The script drives Playwright's own Chromium (installed by
`python -m playwright install chromium`) in the background with a clean profile. If that download fails, use an
installed browser instead, before the same commands: `set PLAYWRIGHT_CHANNEL=msedge` (Windows cmd) or
`$env:PLAYWRIGHT_CHANNEL="msedge"` (PowerShell).

Optional: `set PLAYWRIGHT_HEADED=1` (Windows) or `export PLAYWRIGHT_HEADED=1` (macOS/Linux) before the live run to
watch the browser. Delete the `outputs/` folder before the final run so that it holds one clean attempt.

Everything is written to `outputs/`: `raw/run_*/` (HTML captures + `manifest.json` with SHA-256), `project.sqlite`,
`figures/` (6 PNG + CSV tables), `database_checks.json`, `metrics.json`, `future_scenarios.csv`, and more.

## Extra (not part of the graded two-security pipeline)

```
python scripts/top40_forecast.py       # reads the share list from uzse.uz, top 40 by 3-month turnover, forecasts + signal
python scripts/top40_forecast.py --replay-manifest outputs_top40/run_<time>/manifest.json   # offline re-analysis
```

`top40_forecast.py` opens about 70 share pages at a pace of one every few seconds (15-30 minutes). Its output goes
to `outputs_top40/` and is not used by REPORT.md. Its BUY*/SELL*/HOLD column is a pre-declared statistical rule on the
past window (t-test and Wilcoxon test, Bonferroni-corrected), not investment advice.
