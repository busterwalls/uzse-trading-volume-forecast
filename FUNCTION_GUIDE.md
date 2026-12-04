# Final project — starter contracts

These APIs make the supplied teaching benchmark independently checkable. Adapt source-specific
collection code for the chosen website. A different architecture is acceptable when the submitted
adapter preserves these public contracts and the project evidence. Written explanations belong in
`REPORT.md`; docstrings describe implementation only. Do not put completed report answers here.

Use Python 3.12. The teaching fixture uses a currency-neutral placeholder;
independent projects must retain their chosen source's currency and units.
Functions must operate on other valid datasets and must not hard-code supplied
fixture results. Invalid numeric data, duplicate keys, reset counters, unaligned splits and conflicts
raise `ValueError`. Do not mutate DataFrame inputs. pandas timestamps are timezone-aware and normalized to Asia/Tashkent (UTC+05:00).

## Canonical panel

One row is one fixed product, seller and variant over one half-open sales interval `[start, end)`.
A new seller/variant needs a new product identifier. One product's intervals cannot overlap.

| Column | Contract |
|---|---|
| `product_id` | Stable nonempty string; primary product identity |
| `product_name`, `seller_id`, `variant`, `currency` | Nonempty strings fixed within that product; use the source-defined currency. The teaching fixture has an unspecified placeholder |
| `interval_start`, `interval_end` | Asia/Tashkent (+05:00) timestamps; end strictly after start |
| `price_start` | Positive price in the stated currency, available at interval start; missing allowed |
| `rating_start` | Rating on a documented 1–5 scale, available at interval start; missing allowed |
| `review_count_start` | Exact nonnegative integer review count, available at interval start; missing allowed |
| `sales_units` | Exact nonnegative integer unit count for this interval; missing targets are excluded with a recorded reason before this model panel is built |
| `is_weekend`, `is_holiday` | Daily 0/1 indicators or coarse-interval fractions between 0 and 1; define local timezone/calendar separately |
| `source_url` | Nonempty source page URL |
| `source_kind` | `teaching_fixture` in the benchmark; use a truthful documented category for the real source |
| `raw_path` | Path to the retained raw capture supporting the row |
| `capture_sha256` | Lowercase 64-character SHA256 of that raw capture |
| `collected_at_tashkent` | Actual collection time, separate from historical interval dates |

An unavailable field remains missing. No rating or review count becomes zero merely because it
was not displayed. Retain all raw fields, collection failures and exclusion decisions outside the
clean analytical panel. The minimum of 20 applies after target validation, separately to each product.

The canonical key is `(product_id, interval_start)`. Reject duplicates even when their values agree;
deduplication belongs in an earlier logged collection stage. Identity, currency and source kind must
remain fixed within a product. A real mixed-currency project needs an explicitly sourced conversion
and must preserve original prices. Public tests do not establish sales-source validity.

## `collect_history(url, raw_dir) -> pandas.DataFrame`

For the teaching benchmark, use Playwright to navigate the supplied JavaScript archive, wait for
actual rendered rows, click Load next archive batch until completion, and enforce a finite batch
limit and timeout. A failed document or unfinished archive must not silently become a successful
empty dataset. Use a new run subdirectory under `raw_dir` to preserve previous evidence.

Save every fully rendered batch as UTF-8 HTML. Save `manifest.json` with `source_kind`,
`history_dates_are_not_capture_dates`, requested URL and a `captures` list. Each capture records
`path`, `sha256`, `rows`, `collected_at_tashkent` and `url`. Add `status=complete` on success;
on launch/navigation/collection failure save `status=failed`, error type/message, failure time and any completed captures before re-raising. The final capture supports all 168 benchmark
rows. Return the validated canonical panel. Locator extraction, Beautiful Soup or standard-library
HTML parsing can follow the browser visit; reading archive.js directly does not meet this API.

Default launch uses the Playwright-managed Chromium installed by
`python -m playwright install chromium`. The optional environment variable
`PLAYWRIGHT_CHROMIUM_EXECUTABLE` can point to an instructor-provisioned system browser.
Do not set that variable on ordinary student machines unless the browser is already provisioned.

The benchmark exposes 84 daily rows for each of two original synthetic products. A real adapter
must preserve the site's actual meanings, units, access conditions and collection evidence. The
fixture is a development source unless the instructor explicitly assigns it as the assessment source.

## `replay_history(manifest_path) -> pandas.DataFrame`

Read a completed collection manifest and its retained HTML captures without any browser or network
request. Verify every listed capture SHA256 before extracting the final rendered rows. Relative
capture paths resolve against the manifest's directory; absolute retained paths are also accepted.
Reject an incomplete/failed manifest or a modified capture. Restore original source/capture metadata
and return the canonical validated panel. When moving evidence to another machine, update its path
mapping without changing the captured bytes, original metadata or hashes, and record that move.

## `validate_panel(panel, min_intervals=20) -> pandas.DataFrame`

Require every canonical column. Return a deep copy with exactly those columns, timestamps
converted to the `Asia/Tashkent` timezone (+05:00) and numeric columns converted
to numeric values, sorted by start and product.
All supplied timestamps must explicitly state an offset or timezone. Reject naive
timestamps rather than guessing the originating timezone. Preserve original
source timestamps in raw evidence, then convert to Asia/Tashkent for analysis.
Require `min_intervals` to be a positive integer, excluding booleans. Reject empty input, blank identity/provenance,
invalid SHA256 text, missing timestamps, infinities, duplicate keys, nonpositive/overlapping
intervals, changed product metadata and products with too few rows. Validate all ranges in the
table. Do not fill missing predictors. The function validates row structure; the student must verify
that the source actually measures interval sales and that captured file hashes match.

## `sales_from_cumulative(times, totals) -> pandas.DataFrame`

This helper applies only to exact compatible cumulative unit counters for the same product.
Require equal-length one-dimensional inputs, at least two timestamps, strictly increasing unique
times, and finite nonnegative integer totals. Return `interval_start`, `interval_end`, `sales_units`
for adjacent differences. There are `n - 1` intervals from `n` snapshots: 21 snapshots yield 20
intervals. Reject a negative change as a reset/correction; do not clip it to zero. A rolling “sold
in the last month” badge, rank, stock change, rounded `1k+` counter or review count cannot be
passed off as this kind of cumulative sales counter.

## `split_panel(panel, test_intervals=4) -> (train, test)`

Validate the panel and require the products to share identical interval start/end pairs. Use the
last `test_intervals` distinct starts for the common holdout. Keep at least 16 earlier intervals per
product. Require a positive integer holdout length. Training target intervals must end before or
exactly when the first holdout interval begins. Return independent sorted DataFrames. Use the
same chronological cut for every product. Do not randomly shuffle observations across time.

For real products with unequal calendars, document alignment and exclusion before calling this
starter. Weekly/monthly/quarterly/yearly periods require explicit boundaries and an appropriate
calendar. This starter's synthetic daily future generator is not a general calendar library.

## `demand_function(x, a, b, c) -> numpy.ndarray`

Implement the three-parameter benchmark model:

`expected_units = a * (price_start / p_ref)**(-b) * exp(c * is_weekend)`

Here `x` has shape `(2, n)` and contains positive price ratios in row zero and calendar indicators
or fractions in row one. Inputs and output use float64. Reject nonfinite inputs, wrong dimensions
or nonpositive price ratios. `a` has units of interval sales. `b` and `c` are dimensionless fitted
associations. This is a model of observed demand patterns, not a causal estimate of customer
response to a price intervention.

## `fit_sales_curve(train_product) -> dict`

Fit exactly one product's training rows with `scipy.optimize.curve_fit`. Keep at least 16 complete
price/target rows. Derive `p_ref` as the training median price. Fit the benchmark three-parameter
model with initial values `[max(mean_sales, 0.1), 1, 0]`, lower bounds `[0, -5, -2]` and upper bounds
`[infinity, 5, 2]`. The sign of the fitted price association is not predetermined. Limit optimizer
iterations and capture warnings. Require full rank in `[1, log(price/p_ref), weekend]`.

Return `parameters` (length 3), `covariance` (3 × 3), `p_ref`, `condition_number` of covariance,
`fitted`, `residuals` (actual minus fitted), `n_train`, `warnings`, `price_min`, `price_max`.
Fitted/residual arrays follow retained training rows sorted by interval start.

Poorly identified models need a simpler justified alternative. A weekly archive with a constant
weekend fraction cannot identify `c`. For an independently selected source, implement a documented
two-parameter or otherwise simpler model adapter; preserve a three-parameter benchmark function
for public tests. Extra rating/holiday terms need enough training data and actual predictor variation.
A covariance matrix or optimizer success does not establish reliable forecasting. Its diagonal is
parameter variance under the fitting assumptions, not a future-sales prediction interval.

## `predict_sales(rows, fit) -> numpy.ndarray`

Use the fit's saved `p_ref` and `parameters` with the rows' start prices and weekend information.
Return nonnegative expected sales in input row order. Do not fit or recalculate `p_ref` here.
The benchmark's bound on `a` ensures nonnegative output. Missing input prices require a documented
training-only imputation adapter or exclusion; do not learn an imputation value from holdout rows.

A holdout replay using its realized start price is a **conditional** prediction. It is not a
multi-interval forecast from the original cutoff. A genuine future forecast uses planned/frozen
price and rating scenarios declared at the forecast origin; unknown future values are assumptions.

## `regression_metrics(actual, predicted) -> dict`

Require same-sized finite nonempty one-dimensional arrays. Return `mae`, `rmse`, `n` using
scikit-learn metrics and `sqrt(mean_squared_error(...))`, which works across supported versions.
MAE and RMSE have units of interval sales. Zero actual sales are valid. Evaluate a last-observed-sales
baseline on the identical holdout; add a seasonal baseline only if enough relevant periods exist.

## `classify_demand(train, test) -> dict` — optional extension

Define high demand separately for each product as sales strictly greater than that product's
**training median**. Train one `KNeighborsClassifier` per product on start price, start rating,
start review count, weekend and holiday features. Use a Pipeline with training-fitted median
imputation (and missing indicators), StandardScaler and KNN (`k=min(5,n_train)`). Test labels must
use the frozen training threshold. Return `metrics` by product with threshold, F1, majority-baseline
F1 and a 2 × 2 confusion matrix for label order `[0,1]`; return `predictions` with actual/predicted
classes and thresholds. Set `zero_division=0`. This classification task complements interval-unit
regression; classification probabilities do not become predicted sales counts.

## `create_store(db_path) -> SQLAlchemy Engine`

Use SQLAlchemy 2.0 and SQLite. `:memory:` is valid for tests. Create normalized `products`,
`raw_captures` and `observations` tables. Enable SQLite foreign keys on **every new connection**.
`products.product_id` is the product key. `raw_captures.raw_path` is a capture key and retains its
hash, URL and collection time. `observations` references both tables, has composite primary key
`(product_id, interval_start)`, and stores interval end, numeric measurements and source kind.
Use database constraints for nonnegative sales/review counts, positive nonmissing prices, valid
ratings/calendar ranges and positive interval duration. Store timestamps as consistently formatted
Asia/Tashkent (+05:00) ISO strings or an equivalently ordered type. No raw string concatenation of user query values.

## `store_panel(engine, panel) -> dict`

Validate with `min_intervals=1` to permit a later incremental batch. Insert the full batch in one
transaction. Preserve identity and capture metadata. Identical existing product intervals count as
`existing`; new intervals count as `inserted`. Return `{'inserted': n, 'existing': m}`. An identical
analytical observation captured again may retain its original observation-to-capture link; keep the
new capture in the capture table. Changed product identity, a reused raw path with different hash/
metadata, changed source kind for an existing product, overlaps with previously stored intervals,
or changed analytical measurements for an existing interval raise `ValueError` and roll
back the entire batch. A new database row must never replace older data silently. Use bound values.

## `extract_panel(engine) -> pandas.DataFrame`

Query the normalized tables using SQLAlchemy joins, with one output row per observation. Return
canonical columns with Asia/Tashkent (+05:00) timestamps in canonical order. Do not multiply sales by joining to
individual reviews. Reconcile database counts and per-product sales sums with the cleaned panel.
Dispose of the engine after use. Archive all collected raw fields and audit events in the student's
database design as additional tables/JSON where the canonical analytical schema does not cover them.

## `make_figures(panel, predictions, outdir) -> list[str]`

Save and close six readable Matplotlib PNG figures: `sales.png`, `prices.png`, `reviews.png`,
`price_sales.png`, `correlations.png`, `forecast_residuals.png`. The review figure includes both
rating and review count; keep units distinct. Show per-product Spearman matrices for price,
rating, review count, interval sales and calendar fields. A constant field has undefined correlation;
retain/mask that absence instead of reporting a fabricated zero. Never assign arbitrary numeric
product IDs for correlation. The forecast figure shows training observations and fitted units, observed holdout units, the
last-value baseline, conditional holdout predictions and future scenario lines, with chronological
boundaries. Show holdout residuals against fitted units and time. Save per-product Spearman
matrices and pairwise nonmissing sample-count matrices as CSV alongside the heatmap. Each prediction row requires `product_id`,
`interval_start`, `sales_units` (missing for future rows) and `predicted_units`.

The provided `scripts/run_project.py --replay-manifest PATH` rebuilds from saved evidence without
a live visit. Omit that option to collect a new browser run. The script calls completed APIs for collection, storage and conditional
holdout evaluation. It deliberately leaves genuinely future scenarios and source-specific changes
for the student. The notebook is an execution/display workspace. All interpretation is written once
in `REPORT.md`. Optional classification is not called by the provided student orchestrator.
