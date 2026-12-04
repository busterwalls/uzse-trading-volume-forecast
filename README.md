# UZSE Trading Volume Forecast

An auditable data pipeline that collects daily trading data from the **Tashkent Stock Exchange (UZSE)**, validates it, stores it in a normalized database, explores it, and forecasts daily trading volume against honest baselines.

Final project for *Data Exploration and Extraction*, MSc Data Science, Turin Polytechnic University in Tashkent (2026).

**Stack:** Python · Playwright · pandas · NumPy · SQLAlchemy + SQLite · SciPy · scikit-learn · Matplotlib · unittest

---

## What it does

```
uzse.uz ──Playwright──▶ raw HTML (immutable, SHA-256) ──parse──▶ validated panel
        ──SQLAlchemy──▶ SQLite (keys, FKs, CHECKs) ──▶ EDA (6 figures)
        ──SciPy curve_fit──▶ holdout evaluation vs baselines ──▶ 4-day scenarios
```

- **Securities:** Agrobank (AGBA, `UZ7001560000`) and the Republican Commodity Exchange (URTS, `UZ7043200003`).
- **Window:** rolling 3 months, read from the clock (final run: 27.08–27.11.2026), **64 trading days per security, 128 observations**.

## Key points

**Collection (Playwright).** Fills the site's date fields, waits for content, handles hidden paginated rows, and uses bounded timeouts and retries. Each capture is saved with its URL, Asia/Tashkent timestamp and SHA-256 in a manifest. Tables can be rebuilt from the raw files without visiting the site again (`--replay-manifest`).

**Validation.** Parsed rows are reconciled against the exchange's own period summary (row count, total shares, turnover, min/max close). This check caught a parser bug that dropped 8 flat-price AGBA rows (51 parsed vs 59 announced). The pipeline also checks for duplicates, gaps against the market calendar, non-finite values and impossible prices. Rejected rows go to an audit table.

**Storage (SQLAlchemy + SQLite).** A normalized schema (products, observations, captures) with primary and foreign keys, unique interval identity and CHECK constraints. Replaying the data inserts no duplicates, and an invalid batch rolls back in one transaction. SQL aggregates are reconciled with pandas.

**Exploration.** Volume is heavy-tailed. The strongest same-day association is the previous day's volume (Spearman ρ = 0.43 for URTS, 0.36 for AGBA, n = 63). For AGBA the price association is weak (0.14).

**Model.** Per security, `expected_units = a · (price_start / p_ref)^(−b)`, fitted with `scipy.optimize.curve_fit`. It is evaluated on a chronological 4-day holdout against last-value and training-mean baselines, with MAE and RMSE from scikit-learn, cross-checked in NumPy.

| Holdout (4 days) | Curve MAE | Last-value MAE | Curve RMSE | Last-value RMSE |
|---|---|---|---|---|
| AGBA | 27,014 | **17,594** | **28,789** | 32,687 |
| URTS | **69,032** | 73,538 | **105,460** | 113,343 |

**Honest result:** the price term is not identified, so the curve behaves almost like a flat level. Four holdout days cannot rank the models reliably: shifting the window by four days reversed part of the ranking. The holdout, baselines and metrics were fixed in advance and not tuned after seeing the results.

**Extras.** A KNN classifier for high-volume days (F1 = 0.86 for URTS, 0 for AGBA). Conditional 4-day scenarios (price unchanged / −5%). A screening script over 73 UZSE shares with Bonferroni-corrected t-tests and Wilcoxon tests.

**Tests:** 61 unit and integration tests, including a mocked UZSE server, parser regressions, replay hash checks and DB rollback.

## Next steps

- Add lagged-volume features, since they are the strongest signal found.
- Use a longer window and walk-forward validation instead of a single 4-day holdout.
- Try log-volume or count models for the heavy-tailed target.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m playwright install chromium

python scripts/run_uzse.py                 # live collection + full pipeline
python scripts/run_uzse.py --replay-manifest outputs/raw/run_<timestamp>/manifest.json   # offline replay
python -m unittest discover -s tests -p "test_*.py" -v
```

See `RUN_UZSE.md` for details, `REPORT.md` for the full analysis, `docs/DATA_DICTIONARY.md` for the schema, and `AI_USE.md` for the AI-assistance disclosure.

*Data source: Tashkent Republican Stock Exchange (UZSE), https://www.uzse.uz. Not investment advice.*
