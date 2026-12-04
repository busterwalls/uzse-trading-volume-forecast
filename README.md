# Final project — Retail evidence to conditional sales forecasts

**Course:** Data Exploration and Extraction, MSc Data Science  
**Marks:** 100  
**Python:** 3.12  
**Expected work:** 18–25 hours of active work, plus the time needed to collect observations.

## Project outcome

Build an auditable pipeline for at least two specific retail products. Use Playwright to collect web evidence, NumPy and pandas to organize it, SQLAlchemy to store and query it, Matplotlib to explore it, and `scipy.optimize.curve_fit` to estimate a separate sales function for each product. Evaluate against a simple baseline and predict the next four intervals under explicit scenarios. Use scikit-learn regression metrics. A classifier is an optional extension.

A product means an exact listing/variant/seller combination, not a whole brand. Two iPhone capacities are two variants; all iPhones are not one SKU. Choose a website such as Amazon, Alibaba, Yandex market, another accessible shop (Uzum not allowed, as it was demonstrated during lecture case), or an authorized merchant analytics page. A named website is an example, not a promise that it exposes historical sales. Qualify the source before committing to it.

Read FUNCTION_GUIDE.md for the starter APIs. You may adapt the collection adapter and schema to your selected source while preserving the tested helper contracts. Explain adaptations in REPORT.md. Complete REPORT.md in place. The notebook presents reproducible evidence; it has no separate written assignment. Keep AI disclosure only in AI_USE.md.

## AI assistance and ownership of decisions

Generative AI is permitted as an **assistant**, such as code drafts, debugging, and editing. Students must still select and justify the source and measurement method, collection/validation strategy, database structure, and per-product modeling/evaluation approach. Do not submit unverified AI-generated facts, fabricated observations, invented citations, or code that you cannot explain.

Complete the structured `AI_USE.md` **even if you used no AI**. Disclose material AI involvement in code, analysis, and writing; document student changes and concrete validation. In `REPORT.md` §§1, 3 and 5 explain the key alternatives considered, the choices made, and why; these are *technical decision records*, not a second AI-use declaration.

During the oral defense, be prepared to explain selected evidence and make one small, curriculum-aligned change to your submitted implementation (for example, adjusting a parser, validation check, SQL query, or chronological model evaluation). The task tests understanding, **not whether AI was used**. See `AI_USE.md`, `RUBRIC.md`, and `SUBMISSION.md` for documentation and assessment rules.

## P1 — Establish a feasible measurement design

Use one cadence and a shared calendar for both products. Collect **at least 20 observed, non-overlapping intervals per product**: at least 40 product-interval facts. Daily, weekly, monthly, quarterly, or yearly series are valid when the exact product exists through the full period and the source supports the measurements. Prefer 60–90 daily or weekly intervals. Twenty is a minimum for a small demonstration.

Two valid routes are:

1. **Historical records:** a web source exposes dated, non-overlapping unit-sale history. Save the source's historical dates separately from the date you scrape it.
2. **Prospective collection:** repeatedly observe a genuine cumulative units-sold counter. At least **21 boundary readings** are needed for 20 increments. Record the actual boundary timestamps; twenty uneven intervals are not twenty equal days. Repeated page visits in one session do not create historical observations.

The pilot deliverable is one browser capture, a field-to-selector/response mapping, two stable product identities, a small parsed table, the sales definition, and a collection schedule. Store it under `data/`. If the source has no suitable unit-sales measure, change source before full collection. Do not bypass login permissions, CAPTCHA, or access restrictions. Stop unsuccessful requests, record the failure, and use an accessible qualifying source.

A rolling “bought in the past month” badge has overlapping windows. A lower-bound badge such as “100+”, a sales rank, stock level, review count, or rating count is not a verified interval-sales count. Do not turn any of them into exact unit sales. Differences in reviews are review activity, not sales. A counter reset, seller change, revision, or negative increment needs investigation and a recorded decision. Never clip negative increments to zero without explanation.

The supplied local teaching archive has two fictional products and 84 daily intervals each. Use it to develop and test the pipeline. It is **synthetic**, with known interval sales, and is not independent real-market collection. It can become the assessed source only when the instructor explicitly assigns a simulation alternative; keep that designation in every output and conclusion. Merely opening the bundled site does not satisfy the independently selected source requirement.

**Evidence:** source pilot, collection plan, identity table, field dictionary, and saved browser evidence. Write the measurement argument once in REPORT.md §1.

## P2 — Collect with Playwright and preserve evidence

Playwright navigation or interaction is compulsory. Wait for observable content, handle pagination/load-more, set bounded timeouts and retries, and log successful and failed collections. Beautiful Soup may parse the rendered HTML; it is optional. A Requests-only collector or manual CSV download alone does not satisfy this requirement.

Preserve rendered HTML and/or JSON captured by the browser. For each capture record requested/final URL, timezone-aware Asia/Tashkent (+05:00) collection time, historical interval timestamps when supplied, evidence path, SHA-256, product identity, and extraction mapping. Keep original displayed text as well as parsed values. A source page collected today cannot supply yesterday's price or rating unless historical evidence supports that value.

Keep raw evidence immutable. Rebuild cleaned tables from it without another live visit. Avoid collecting customer identities; review grades, dates, and aggregate counts are sufficient. Store credentials outside the repository.

**Evidence:** collector, local replay, raw files, collection log, manifest, and at least one recorded collection failure or controlled failure test. Interpretation belongs in REPORT.md §2.

## P3 — Validate, structure, and store

Construct a typed DataFrame and use NumPy for at least one substantive array calculation, such as finite-value checks, counter increments, residuals, or metrics verified against a library result. Normalize textual product fields without losing the original text.

Preserve units, currency, rating scale, seller/variant, interval start and exclusive end, collection time, sales measurement method, and raw evidence link. Unknown observations stay missing. Zero means the source observed zero. Interpolated or fabricated rows do not count toward the 20 observed intervals. Detect duplicates, overlaps, gaps, invalid dates, counter resets, nonfinite values, impossible prices/counts, and rating-scale violations. Check duplicate identity before deduplication and retain a rejection/audit table. Do not combine unlike currencies or changing unit definitions silently. Retain
the source currency with each observation; conversions, when needed, require a
source and a documented method. No particular currency is prescribed.

Use SQLAlchemy with SQLite for schema creation, transactions, loading, querying, and extraction. Normalize at least products, observations, and raw captures/collection runs. Enforce keys, product/evidence foreign keys, unique interval identity and appropriate check constraints. On SQLite enable foreign-key enforcement. Demonstrate that replay inserts no duplicate facts and an invalid batch rolls back. Query related records and an aggregate through SQLAlchemy into pandas, then reconcile database counts and totals against the cleaned panel. A CSV export is not database storage.

**Evidence:** clean panel, validation/rejection tables, schema description, SQLite database, replay/rollback checks, and joined/aggregate extracts. Interpretation belongs in REPORT.md §3.

## P4 — Explore product, price, reviews, and calendar relationships

Use Matplotlib to show the following evidence, combining panels when useful:

1. Interval sales and prices over time for each product.
2. Rating grades and review counts over time, with missing values visible.
3. Price versus sales by product, with relevant calendar groups distinguished.
4. Product-specific numeric correlation heatmaps and pairwise sample sizes.
5. Observed, training fit, untouched holdout predictions, baseline, and future scenario forecasts, with boundaries marked.
6. Residuals against fitted sales and time; include a simple lag diagnostic if the series permits.

Include a saved summary table of sample sizes, observed interval coverage, units sold, price variation, rating/review variation and missingness. An offer-price × units calculation is an estimated revenue measure unless the source verifies transaction prices. Label its assumptions.

Use Pearson and/or Spearman correlation with the method stated. Product identity is categorical. Use separate product matrices; a pooled analysis may add one-hot product indicators. Do not assign SKU A=1 and SKU B=2 and interpret their arbitrary codes as a numeric effect. Display undefined constant-column correlations as missing, not zero. Associations do not establish causal customer response.

Normalize stored analysis and capture timestamps to `Asia/Tashkent` (UTC+05:00);
also document the website's original timezone, weekend convention and holiday
jurisdiction. Calendar flags must reflect the documented market calendar, not
assume Uzbekistan holidays for a foreign site. For daily series use appropriate flags. For weeks, months, quarters and years use weekend/holiday day counts or fractions; the first day's flag does not describe a whole month. If there is no holiday or no rating variation, record that the corresponding effect cannot be estimated. Use a cited calendar source for real holidays; teaching-site holiday flags are fictional and must stay labeled as such.

Use predictors known at the forecast origin. An end-of-day rating contains information unavailable at that day's start. Use beginning-of-interval values, a properly lagged value, or a dated review history with availability timestamps. A current rating scraped today must not be copied backward across a historical sales series.

**Evidence:** tables and figures under `outputs/`. Captions and findings belong once in REPORT.md §4.

## P5 — Fit a defensible sales function for each product

Freeze one common chronological cutoff: reserve the last four observed intervals per product as untouched final evaluation data. At the minimum, 16 intervals remain for fitting. With longer data, you may reserve a larger final block stated before model selection. Use only training data for cleaning decisions learned from data, scaling, reference price, thresholds, feature selection and parameter tuning. Do not randomly shuffle the panel across time. If tuning, use earlier expanding-window splits, keeping both product rows for each timestamp in the same temporal partition.

Specify an equation and fit it with `scipy.optimize.curve_fit` separately for each product. A two-parameter starting model is:

`expected interval units = a * (price_at_start / training_reference_price) ** (-b)`.

A third weekend parameter may be added as `* exp(c * weekend_flag)` for daily data when identifiable. The starter demonstrates this form. Other simple, justified forms are allowed. Record units, parameter meaning, starting values, bounds, reference price, sample size, fitted values, covariance and convergence warnings. Use finite float64 inputs. Inspect variation, parameter identifiability and covariance condition; simplify a model whose predictors are constant or collinear. Do not force all candidate predictors into 16 training rows. Ratings/holidays can be explored without estimating unsupported coefficients.

Compare against a baseline fixed before evaluation: the last training interval's sales, carried forward across the holdout, is the starter baseline. Report MAE and RMSE per product with scikit-learn metrics and an independent NumPy check. Save predictions and errors, not just scores. A model that fails to beat its baseline can earn full evaluation marks when evaluated and interpreted correctly.

Distinguish two evaluation claims. Using realized holdout starting prices is a **conditional retrospective replay**, not an ex ante four-step forecast from the training cutoff. For an ex ante test, freeze assumed/planned holdout prices and ratings at that cutoff and save that scenario before evaluating. Label the evaluation type in outputs. Never use future realized sales, reviews or ratings as features. Avoid claiming broad predictive reliability from four held-out points.

**Evidence:** split table, model specifications/parameters/diagnostics, holdout predictions and baseline metrics. Interpretation belongs in REPORT.md §5.

## P6 — Forecast, reproduce, and defend

After saving final evaluation results, refit the selected equation on all observed data. Forecast the **next four intervals per product**. Provide a separate scenario table with interval dates, planned price, available/held rating, calendar variables and the origin timestamp. Add one changed-price scenario and compare its predicted sales with the base scenario. These are conditional forecasts, not observed future sales or a causal pricing experiment.

Parameter covariance is not a sales prediction interval. If the data do not support justified predictive uncertainty, state that limitation and show a transparent scenario range rather than inventing a confidence band. Explain stockouts, promotions, selection bias, measurement error, temporal dependence and short history where relevant. Observed unit sales under stock constraints are not unconstrained demand, and aggregate correlations do not reveal individual customer psychology.

The required scikit-learn contribution is regression scoring with `mean_squared_error` and MAE. Optional: classify above/below-training-median sales with a taught estimator, training-only preprocessing and a majority baseline. Classification does not replace the per-product continuous curve-fit model.

Provide a command sequence that rebuilds from saved raw evidence through SQLAlchemy to all outputs, without network access. Run tests and restart/run the notebook from top to bottom. Be prepared to trace a selected forecast to its parameters, database rows and raw evidence, explain your technical decisions, and complete a small implementation change during a short oral defense.

**Evidence:** future scenarios, forecasts, replay commands and final limitations in REPORT.md §6. See RUBRIC.md and SUBMISSION.md.
