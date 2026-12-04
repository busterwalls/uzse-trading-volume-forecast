"""Final-project helpers. Exact input/output rules: FUNCTION_GUIDE.md.

Layout of this file (read it top to bottom):
  1. small validators                 (_positive_int, _to_tashkent, _numeric)
  2. panel validation and splitting   (validate_panel, sales_from_cumulative, split_panel)
  3. demand curve                     (demand_function, fit_sales_curve, predict_sales, regression_metrics)
  4. optional classifier              (classify_demand)
  5. SQLite store                     (create_store, store_panel, extract_panel, ...)
  6. browser collection and replay    (collect_history, replay_history)
  7. figures                          (make_figures, implemented in src/figures.py)

Docstrings describe the implementation only. Written explanations are in REPORT.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import warnings
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Asia/Tashkent"
TS_DTYPE = f"datetime64[ns, {TZ}]"

COLUMNS = [
    "product_id",
    "product_name",
    "seller_id",
    "variant",
    "currency",
    "interval_start",
    "interval_end",
    "price_start",
    "rating_start",
    "review_count_start",
    "sales_units",
    "is_weekend",
    "is_holiday",
    "source_url",
    "source_kind",
    "raw_path",
    "capture_sha256",
    "collected_at_tashkent",
]
TEXT_COLUMNS = ["product_id", "product_name", "seller_id", "variant", "currency", "source_url", "source_kind", "raw_path"]
TIME_COLUMNS = ["interval_start", "interval_end", "collected_at_tashkent"]
FIXED_PER_PRODUCT = ["product_name", "seller_id", "variant", "currency", "source_kind"]
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
MIN_TRAIN = 16


# --------------------------------------------------------------------------- 1. validators
def _positive_int(value, name):
    """Accept a real positive integer; booleans are rejected on purpose."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _to_tashkent(values, name):
    """Parse timestamps that carry an offset and return them in Asia/Tashkent.

    Naive or missing timestamps raise ValueError: the zone is never guessed.
    Each value goes through UTC first, so mixed offsets in one column are fine.
    """
    converted = []
    for value in list(values):
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            raise ValueError(f"{name}: missing timestamp")
        try:
            stamp = pd.Timestamp(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name}: invalid timestamp {value!r}") from exc
        if pd.isna(stamp):
            raise ValueError(f"{name}: missing timestamp")
        if stamp.tzinfo is None:
            raise ValueError(f"{name}: timestamp has no offset or timezone: {value!r}")
        converted.append(stamp.tz_convert("UTC"))
    index = pd.DatetimeIndex(converted)
    return index.tz_convert(TZ).astype(TS_DTYPE)


def _numeric(series, name, *, allow_missing, minimum=None, maximum=None, positive=False, integer=False):
    """Convert to float64 and enforce range rules. Returns a numpy array (NaN = missing)."""
    try:
        values = pd.to_numeric(series, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name}: non-numeric values") from exc
    array = values.to_numpy(dtype="float64", na_value=np.nan)
    if np.isinf(array).any():
        raise ValueError(f"{name}: infinite values")
    missing = np.isnan(array)
    if missing.any() and not allow_missing:
        raise ValueError(f"{name}: missing values are not allowed")
    present = array[~missing]
    if positive and (present <= 0).any():
        raise ValueError(f"{name}: values must be positive")
    if minimum is not None and (present < minimum).any():
        raise ValueError(f"{name}: values below {minimum}")
    if maximum is not None and (present > maximum).any():
        raise ValueError(f"{name}: values above {maximum}")
    if integer and (present != np.floor(present)).any():
        raise ValueError(f"{name}: values must be whole numbers")
    return array


# --------------------------------------------------------------------------- 2. panel
def validate_panel(panel, min_intervals=20):
    """Validate the canonical panel and return a cleaned deep copy (input is never changed)."""
    min_intervals = _positive_int(min_intervals, "min_intervals")
    if not isinstance(panel, pd.DataFrame):
        raise ValueError("panel must be a pandas DataFrame")
    absent = [c for c in COLUMNS if c not in panel.columns]
    if absent:
        raise ValueError(f"missing columns: {absent}")
    if panel.empty:
        raise ValueError("panel is empty")

    df = panel.loc[:, COLUMNS].copy(deep=True).reset_index(drop=True)

    for col in TEXT_COLUMNS:
        ok = df[col].map(lambda v: isinstance(v, str) and v.strip() != "")
        if not ok.all():
            raise ValueError(f"{col}: empty or non-text identity/provenance value")
    if not df["capture_sha256"].map(lambda v: bool(SHA_RE.match(v))).all():
        raise ValueError("capture_sha256 must be 64 lowercase hex characters")

    for col in TIME_COLUMNS:
        df[col] = pd.Series(_to_tashkent(df[col].tolist(), col), index=df.index)

    df["price_start"] = _numeric(df["price_start"], "price_start", allow_missing=True, positive=True)
    df["rating_start"] = _numeric(df["rating_start"], "rating_start", allow_missing=True, minimum=1, maximum=5)
    df["review_count_start"] = _numeric(
        df["review_count_start"], "review_count_start", allow_missing=True, minimum=0, integer=True
    )
    df["sales_units"] = _numeric(df["sales_units"], "sales_units", allow_missing=False, minimum=0, integer=True).astype(
        "int64"
    )
    df["is_weekend"] = _numeric(df["is_weekend"], "is_weekend", allow_missing=False, minimum=0, maximum=1)
    df["is_holiday"] = _numeric(df["is_holiday"], "is_holiday", allow_missing=False, minimum=0, maximum=1)

    if df.duplicated(["product_id", "interval_start"]).any():
        raise ValueError("duplicate (product_id, interval_start) keys")
    if (df["interval_end"] <= df["interval_start"]).any():
        raise ValueError("interval_end must be strictly after interval_start")
    for col in FIXED_PER_PRODUCT:
        if (df.groupby("product_id")[col].nunique() > 1).any():
            raise ValueError(f"{col} changes inside one product")
    for pid, group in df.groupby("product_id"):
        group = group.sort_values("interval_start")
        next_start = group["interval_start"].iloc[1:].reset_index(drop=True)
        this_end = group["interval_end"].iloc[:-1].reset_index(drop=True)
        if (next_start < this_end).any():
            raise ValueError(f"overlapping intervals in product {pid}")
    if (df.groupby("product_id").size() < min_intervals).any():
        raise ValueError(f"every product needs at least {min_intervals} intervals")

    return df.sort_values(["interval_start", "product_id"], kind="mergesort").reset_index(drop=True)


def sales_from_cumulative(times, totals):
    """Turn n cumulative readings into n-1 interval sales (negative change = reset = error)."""
    time_values = np.asarray(times, dtype=object)
    if time_values.ndim != 1 or len(time_values) < 2:
        raise ValueError("times must be one-dimensional with at least two readings")
    try:
        total_values = np.asarray(totals, dtype="float64")
    except (ValueError, TypeError) as exc:
        raise ValueError("totals must be numeric") from exc
    if isinstance(totals, np.ndarray) and totals.dtype == bool:
        raise ValueError("totals must not be boolean")
    if total_values.ndim != 1 or len(total_values) != len(time_values):
        raise ValueError("times and totals must be one-dimensional and equally long")
    if not np.isfinite(total_values).all() or (total_values < 0).any() or (total_values != np.floor(total_values)).any():
        raise ValueError("totals must be finite non-negative whole numbers")

    stamps = _to_tashkent(list(time_values), "times")
    if not (stamps.is_unique and stamps.is_monotonic_increasing):
        raise ValueError("times must be strictly increasing and unique")
    steps = np.diff(total_values.astype("int64"))
    if (steps < 0).any():
        raise ValueError("cumulative counter went down (reset or correction)")
    return pd.DataFrame(
        {
            "interval_start": pd.Series(stamps[:-1]),
            "interval_end": pd.Series(stamps[1:]),
            "sales_units": steps.astype("int64"),
        }
    )


def split_panel(panel, test_intervals=4):
    """Chronological split with one common cut for every product (never shuffles)."""
    test_intervals = _positive_int(test_intervals, "test_intervals")
    df = validate_panel(panel)
    grids = {pid: set(zip(g["interval_start"], g["interval_end"])) for pid, g in df.groupby("product_id")}
    first = next(iter(grids.values()))
    if any(grid != first for grid in grids.values()):
        raise ValueError("products do not share identical interval start/end pairs")
    starts = sorted(df["interval_start"].unique())
    if len(starts) - test_intervals < MIN_TRAIN:
        raise ValueError(f"at least {MIN_TRAIN} training intervals must remain")
    cut = starts[-test_intervals]
    train = df[df["interval_start"] < cut].sort_values(["interval_start", "product_id"]).reset_index(drop=True)
    test = df[df["interval_start"] >= cut].sort_values(["interval_start", "product_id"]).reset_index(drop=True)
    if train["interval_end"].max() > test["interval_start"].min():
        raise ValueError("a training interval ends after the holdout begins")
    return train, test


# --------------------------------------------------------------------------- 3. demand curve
def demand_function(x, a, b, c):
    """expected_units = a * ratio**(-b) * exp(c * weekend); x has shape (2, n)."""
    try:
        x = np.asarray(x, dtype="float64")
    except (ValueError, TypeError) as exc:
        raise ValueError("x must be numeric") from exc
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError("x must have shape (2, n)")
    if not np.isfinite(x).all():
        raise ValueError("x contains non-finite values")
    if (x[0] <= 0).any():
        raise ValueError("price ratios must be positive")
    for name, value in (("a", a), ("b", b), ("c", c)):
        if not np.isfinite(value):
            raise ValueError(f"parameter {name} is not finite")
    return a * np.power(x[0], -b) * np.exp(c * x[1])


def fit_sales_curve(train_product, model="three_parameter"):
    """Fit one product with scipy curve_fit.

    model="three_parameter" is the benchmark (a, b, c). model="two_parameter" drops the
    weekend term (a, b) for sources where the weekend flag is constant.
    """
    from scipy.optimize import curve_fit

    if model not in ("three_parameter", "two_parameter"):
        raise ValueError("model must be 'three_parameter' or 'two_parameter'")
    needed = ["interval_start", "price_start", "sales_units", "is_weekend"]
    if not isinstance(train_product, pd.DataFrame) or any(c not in train_product.columns for c in needed):
        raise ValueError(f"train_product needs columns {needed}")

    df = train_product.sort_values("interval_start")
    df = df[df["price_start"].notna() & df["sales_units"].notna()]
    if len(df) < MIN_TRAIN:
        raise ValueError(f"need at least {MIN_TRAIN} complete price/target rows, got {len(df)}")
    price = df["price_start"].to_numpy(dtype="float64")
    sales = df["sales_units"].to_numpy(dtype="float64")
    weekend = df["is_weekend"].to_numpy(dtype="float64")
    if not (np.isfinite(price).all() and np.isfinite(sales).all() and np.isfinite(weekend).all()):
        raise ValueError("non-finite training values")
    if (price <= 0).any():
        raise ValueError("prices must be positive")

    p_ref = float(np.median(price))
    ratio = price / p_ref
    three = model == "three_parameter"
    columns = [np.ones_like(ratio), np.log(ratio)] + ([weekend] if three else [])
    if np.linalg.matrix_rank(np.column_stack(columns)) < len(columns):
        raise ValueError("model is not identifiable: predictors are constant or collinear")

    mean_sales = float(sales.mean())
    if three:
        xdata = np.vstack([ratio, weekend])
        func = lambda x, a, b, c: demand_function(x, a, b, c)  # noqa: E731
        start = [max(mean_sales, 0.1), 1.0, 0.0]
        lower, upper = [0.0, -5.0, -2.0], [np.inf, 5.0, 2.0]
    else:
        xdata = np.vstack([ratio, np.zeros_like(ratio)])
        func = lambda x, a, b: demand_function(x, a, b, 0.0)  # noqa: E731
        start = [max(mean_sales, 0.1), 1.0]
        lower, upper = [0.0, -5.0], [np.inf, 5.0]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            popt, pcov = curve_fit(func, xdata, sales, p0=start, bounds=(lower, upper), max_nfev=2000)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"curve_fit failed: {exc}") from exc
    covariance = np.asarray(pcov, dtype="float64")
    if not np.isfinite(popt).all():
        raise ValueError("curve_fit returned non-finite parameters")
    fitted = func(xdata, *popt)
    condition = float(np.linalg.cond(covariance)) if np.isfinite(covariance).all() else float("inf")
    return {
        "model": model,
        "parameters": [float(v) for v in popt],
        "covariance": covariance,
        "p_ref": p_ref,
        "condition_number": condition,
        "fitted": fitted,
        "residuals": sales - fitted,
        "n_train": int(len(df)),
        "warnings": [str(w.message) for w in caught],
        "price_min": float(price.min()),
        "price_max": float(price.max()),
        "start_values": [float(v) for v in start],
        "lower_bounds": [float(v) for v in lower],
        "upper_bounds": [float(v) for v in upper],
    }


def predict_sales(rows, fit):
    """Expected units for rows, using the saved p_ref and parameters (nothing is re-fitted)."""
    if not isinstance(rows, pd.DataFrame) or "price_start" not in rows.columns:
        raise ValueError("rows must be a DataFrame with price_start")
    price = pd.to_numeric(rows["price_start"], errors="coerce").to_numpy(dtype="float64")
    if not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError("every row needs a finite positive price_start")
    params = list(fit["parameters"])
    if len(params) == 2:
        weekend = np.zeros_like(price)
        params = params + [0.0]
    else:
        if "is_weekend" not in rows.columns:
            raise ValueError("rows need is_weekend for the three-parameter model")
        weekend = pd.to_numeric(rows["is_weekend"], errors="coerce").to_numpy(dtype="float64")
        if not np.isfinite(weekend).all():
            raise ValueError("is_weekend must be finite")
    values = demand_function(np.vstack([price / float(fit["p_ref"]), weekend]), *params)
    return np.clip(values, 0.0, None)


def regression_metrics(actual, predicted):
    """MAE and RMSE with scikit-learn; both are in units of interval sales."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    try:
        y = np.asarray(actual, dtype="float64")
        p = np.asarray(predicted, dtype="float64")
    except (ValueError, TypeError) as exc:
        raise ValueError("actual and predicted must be numeric") from exc
    if y.ndim != 1 or p.ndim != 1 or y.size == 0 or y.shape != p.shape:
        raise ValueError("actual and predicted must be non-empty 1-D arrays of the same size")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("non-finite values")
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(math.sqrt(mean_squared_error(y, p))),
        "n": int(y.size),
    }


# --------------------------------------------------------------------------- 4. optional classifier
def classify_demand(train, test):
    """High demand = sales above the product's training median; one KNN pipeline per product."""
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features = ["price_start", "rating_start", "review_count_start", "is_weekend", "is_holiday"]
    metrics, frames = {}, []
    for pid, tr in train.groupby("product_id"):
        te = test[test["product_id"] == pid]
        if te.empty:
            raise ValueError(f"no test rows for product {pid}")
        threshold = float(tr["sales_units"].median())
        y_tr = (tr["sales_units"] > threshold).astype(int).to_numpy()
        y_te = (te["sales_units"] > threshold).astype(int).to_numpy()
        pipe = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=min(5, len(tr))),
        )
        with warnings.catch_warnings():
            # a field that is entirely missing (e.g. rating on an exchange) is dropped by the imputer; expected
            warnings.filterwarnings("ignore", message="Skipping features without any observed values")
            pipe.fit(tr[features], y_tr)
            y_hat = pipe.predict(te[features])
        majority = int(np.bincount(y_tr).argmax())
        metrics[pid] = {
            "threshold": threshold,
            "f1": float(f1_score(y_te, y_hat, zero_division=0)),
            "majority_baseline_f1": float(f1_score(y_te, np.full_like(y_te, majority), zero_division=0)),
            "confusion_matrix": confusion_matrix(y_te, y_hat, labels=[0, 1]).tolist(),
        }
        frames.append(
            pd.DataFrame(
                {
                    "product_id": pid,
                    "interval_start": te["interval_start"].to_numpy(),
                    "actual_class": y_te,
                    "predicted_class": y_hat,
                    "threshold": threshold,
                }
            )
        )
    return {"metrics": metrics, "predictions": pd.concat(frames, ignore_index=True)}


# --------------------------------------------------------------------------- 5. SQLite store
def _tables():
    """Table definitions (SQLAlchemy Core). Constraints live in the database itself."""
    import sqlalchemy as sa

    meta = sa.MetaData()
    products = sa.Table(
        "products",
        meta,
        sa.Column("product_id", sa.Text, primary_key=True),
        sa.Column("product_name", sa.Text, nullable=False),
        sa.Column("seller_id", sa.Text, nullable=False),
        sa.Column("variant", sa.Text, nullable=False),
        sa.Column("currency", sa.Text, nullable=False),
        sa.Column("source_kind", sa.Text, nullable=False),
        sa.CheckConstraint("length(trim(product_id)) > 0", name="ck_products_id"),
    )
    captures = sa.Table(
        "raw_captures",
        meta,
        sa.Column("raw_path", sa.Text, primary_key=True),
        sa.Column("sha256", sa.Text, nullable=False),
        sa.Column("url", sa.Text, nullable=False),
        sa.Column("collected_at_tashkent", sa.Text, nullable=False),
        sa.CheckConstraint("length(sha256) = 64", name="ck_captures_sha"),
    )
    observations = sa.Table(
        "observations",
        meta,
        sa.Column("product_id", sa.Text, sa.ForeignKey("products.product_id"), nullable=False),
        sa.Column("interval_start", sa.Text, nullable=False),
        sa.Column("interval_end", sa.Text, nullable=False),
        sa.Column("price_start", sa.Float),
        sa.Column("rating_start", sa.Float),
        sa.Column("review_count_start", sa.Integer),
        sa.Column("sales_units", sa.Integer, nullable=False),
        sa.Column("is_weekend", sa.Float, nullable=False),
        sa.Column("is_holiday", sa.Float, nullable=False),
        sa.Column("source_kind", sa.Text, nullable=False),
        sa.Column("raw_path", sa.Text, sa.ForeignKey("raw_captures.raw_path"), nullable=False),
        sa.PrimaryKeyConstraint("product_id", "interval_start", name="pk_observations"),
        sa.CheckConstraint("sales_units >= 0", name="ck_obs_sales"),
        sa.CheckConstraint("review_count_start IS NULL OR review_count_start >= 0", name="ck_obs_reviews"),
        sa.CheckConstraint("price_start IS NULL OR price_start > 0", name="ck_obs_price"),
        sa.CheckConstraint("rating_start IS NULL OR (rating_start >= 1 AND rating_start <= 5)", name="ck_obs_rating"),
        sa.CheckConstraint("is_weekend >= 0 AND is_weekend <= 1", name="ck_obs_weekend"),
        sa.CheckConstraint("is_holiday >= 0 AND is_holiday <= 1", name="ck_obs_holiday"),
        sa.CheckConstraint("interval_end > interval_start", name="ck_obs_interval"),
    )
    audit = sa.Table(
        "audit_events",
        meta,
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("event_time", sa.Text, nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("detail", sa.Text, nullable=False),
    )
    return meta, products, captures, observations, audit


def create_store(db_path):
    """Create (or open) the SQLite store; foreign keys are switched on for every connection."""
    import sqlalchemy as sa
    from sqlalchemy import event
    from sqlalchemy.pool import StaticPool

    if str(db_path) == ":memory:":
        engine = sa.create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    else:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        engine = sa.create_engine(f"sqlite:///{path.as_posix()}")

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    _tables()[0].create_all(engine)
    return engine


def _none_if_nan(value):
    return None if pd.isna(value) else float(value)


def _same_number(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))


def store_panel(engine, panel):
    """Insert a validated batch in ONE transaction; any conflict raises ValueError and rolls back."""
    import sqlalchemy as sa

    df = validate_panel(panel, min_intervals=1)
    _, products, captures, observations, _ = _tables()
    inserted = existing = 0

    # capture metadata must be consistent inside the batch
    capture_meta = {}
    for row in df.itertuples(index=False):
        meta = (row.capture_sha256, row.source_url, row.collected_at_tashkent.isoformat())
        if capture_meta.setdefault(row.raw_path, meta) != meta:
            raise ValueError(f"raw_path {row.raw_path!r} appears with different hash/metadata in one batch")

    with engine.begin() as conn:
        for pid, group in df.groupby("product_id", sort=True):
            meta = {c: group[c].iloc[0] for c in FIXED_PER_PRODUCT}
            found = conn.execute(sa.select(products).where(products.c.product_id == pid)).mappings().first()
            if found is None:
                conn.execute(sa.insert(products).values(product_id=pid, **meta))
            elif any(found[k] != v for k, v in meta.items()):
                raise ValueError(f"product {pid!r}: identity, currency or source_kind changed")

        for raw_path, (sha, url, collected) in capture_meta.items():
            found = conn.execute(sa.select(captures).where(captures.c.raw_path == raw_path)).mappings().first()
            if found is None:
                conn.execute(
                    sa.insert(captures).values(raw_path=raw_path, sha256=sha, url=url, collected_at_tashkent=collected)
                )
            elif (found["sha256"], found["url"], found["collected_at_tashkent"]) != (sha, url, collected):
                raise ValueError(f"raw_path {raw_path!r} already stored with different hash/metadata")

        for row in df.itertuples(index=False):
            start, end = row.interval_start.isoformat(), row.interval_end.isoformat()
            values = {
                "price_start": _none_if_nan(row.price_start),
                "rating_start": _none_if_nan(row.rating_start),
                "review_count_start": None if pd.isna(row.review_count_start) else int(row.review_count_start),
                "sales_units": int(row.sales_units),
                "is_weekend": float(row.is_weekend),
                "is_holiday": float(row.is_holiday),
            }
            found = (
                conn.execute(
                    sa.select(observations).where(
                        observations.c.product_id == row.product_id, observations.c.interval_start == start
                    )
                )
                .mappings()
                .first()
            )
            if found is not None:
                same = found["interval_end"] == end and all(
                    _same_number(found[k], v) if k != "sales_units" else found[k] == v for k, v in values.items()
                )
                if not same:
                    raise ValueError(f"changed measurements for existing interval {row.product_id} {start}")
                existing += 1
                continue
            clash = conn.execute(
                sa.select(sa.func.count())
                .select_from(observations)
                .where(
                    observations.c.product_id == row.product_id,
                    observations.c.interval_start < end,
                    observations.c.interval_end > start,
                )
            ).scalar_one()
            if clash:
                raise ValueError(f"interval {row.product_id} {start} overlaps a stored interval")
            conn.execute(
                sa.insert(observations).values(
                    product_id=row.product_id,
                    interval_start=start,
                    interval_end=end,
                    source_kind=row.source_kind,
                    raw_path=row.raw_path,
                    **values,
                )
            )
            inserted += 1
    return {"inserted": inserted, "existing": existing}


def extract_panel(engine):
    """Join the three tables back into the canonical panel (one row per observation)."""
    import sqlalchemy as sa

    _, products, captures, observations, _ = _tables()
    statement = (
        sa.select(
            observations.c.product_id,
            products.c.product_name,
            products.c.seller_id,
            products.c.variant,
            products.c.currency,
            observations.c.interval_start,
            observations.c.interval_end,
            observations.c.price_start,
            observations.c.rating_start,
            observations.c.review_count_start,
            observations.c.sales_units,
            observations.c.is_weekend,
            observations.c.is_holiday,
            captures.c.url.label("source_url"),
            observations.c.source_kind,
            observations.c.raw_path,
            captures.c.sha256.label("capture_sha256"),
            captures.c.collected_at_tashkent,
        )
        .select_from(
            observations.join(products, observations.c.product_id == products.c.product_id).join(
                captures, observations.c.raw_path == captures.c.raw_path
            )
        )
        .order_by(observations.c.interval_start, observations.c.product_id)
    )
    with engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(statement).mappings().all()]
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    return validate_panel(pd.DataFrame(rows, columns=COLUMNS), min_intervals=1)


def store_aggregates(engine):
    """Per-product aggregate computed inside SQLite (used to reconcile with the pandas panel)."""
    import sqlalchemy as sa

    _, products, captures, observations, _ = _tables()
    statement = (
        sa.select(
            observations.c.product_id,
            sa.func.count().label("n_observations"),
            sa.func.sum(observations.c.sales_units).label("total_units"),
            sa.func.min(observations.c.interval_start).label("first_start"),
            sa.func.max(observations.c.interval_start).label("last_start"),
            sa.func.count(sa.distinct(observations.c.raw_path)).label("n_captures"),
        )
        .group_by(observations.c.product_id)
        .order_by(observations.c.product_id)
    )
    with engine.connect() as conn:
        return pd.DataFrame([dict(r) for r in conn.execute(statement).mappings().all()])


def log_audit_event(engine, kind, detail):
    """Append one audit row (collection failures, exclusions, calendar decisions)."""
    import sqlalchemy as sa

    audit = _tables()[4]
    with engine.begin() as conn:
        conn.execute(
            sa.insert(audit).values(event_time=pd.Timestamp.now(tz=TZ).isoformat(), kind=str(kind), detail=str(detail))
        )


# --------------------------------------------------------------------------- 6. collection and replay
class _RowParser(HTMLParser):
    """Collect the JSON in data-record from every <tr data-testid="history-row">."""

    def __init__(self):
        super().__init__()
        self.records = []

    def handle_starttag(self, tag, attrs):
        if tag != "tr":
            return
        attributes = dict(attrs)
        if attributes.get("data-testid") == "history-row" and attributes.get("data-record"):
            try:
                self.records.append(json.loads(attributes["data-record"]))
            except json.JSONDecodeError as exc:
                raise ValueError("data-record is not valid JSON") from exc


def file_sha256(path):
    """SHA-256 of the file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _records_from_html(text):
    parser = _RowParser()
    parser.feed(text)
    return parser.records


def _panel_from_records(records, *, source_url, raw_path, sha256, collected_at):
    """Records + capture metadata -> validated canonical panel."""
    if not records:
        raise ValueError("no history rows found in the capture")
    df = pd.DataFrame(records)
    df["source_url"] = source_url
    df["raw_path"] = raw_path
    df["capture_sha256"] = sha256
    df["collected_at_tashkent"] = collected_at
    return validate_panel(df)


def _launch_options():
    options = {"headless": os.environ.get("PLAYWRIGHT_HEADED") != "1"}  # set PLAYWRIGHT_HEADED=1 to watch the browser
    executable = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
    channel = os.environ.get("PLAYWRIGHT_CHANNEL")  # "msedge" or "chrome": use an installed browser instead
    if executable:
        options["executable_path"] = executable
    elif channel:
        options["channel"] = channel
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        options["args"] = ["--no-sandbox"]
    return options


def _new_run_dir(raw_dir):
    stamp = pd.Timestamp.now(tz=TZ).strftime("%Y%m%dT%H%M%S%f")
    run_dir = Path(raw_dir) / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _write_manifest(run_dir, manifest):
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def collect_history(url, raw_dir, *, max_batches=40, timeout_ms=15000, retries=2):
    """Teaching-site collector: Playwright opens the page, clicks 'load more' until complete.

    Every rendered batch is saved as UTF-8 HTML plus manifest.json. A failure writes
    status=failed (with completed captures) and re-raises; it never returns an empty panel.
    """
    run_dir = _new_run_dir(raw_dir)
    manifest = {
        "status": "running",
        "source_kind": "teaching_fixture",
        "history_dates_are_not_capture_dates": True,
        "requested_url": url,
        "started_at_tashkent": pd.Timestamp.now(tz=TZ).isoformat(),
        "captures": [],
        "log": [],
    }
    try:
        from playwright.sync_api import sync_playwright

        rows_selector = '[data-testid="history-row"]'
        with sync_playwright() as pw:
            browser = pw.chromium.launch(**_launch_options())
            try:
                page = browser.new_page()
                page.set_default_timeout(timeout_ms)
                for attempt in range(1, retries + 2):
                    try:
                        page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                        page.wait_for_selector(rows_selector)
                        manifest["log"].append({"event": "navigated", "attempt": attempt})
                        break
                    except Exception as exc:  # noqa: BLE001 - logged, then retried or re-raised
                        manifest["log"].append({"event": "navigation_failed", "attempt": attempt, "error": str(exc)})
                        if attempt > retries:
                            raise
                previous = 0
                for batch in range(1, max_batches + 1):
                    page.wait_for_function(
                        "n => document.querySelectorAll('[data-testid=\"history-row\"]').length > n", arg=previous
                    )
                    count = page.locator(rows_selector).count()
                    name = f"capture_{batch:03d}.html"
                    (run_dir / name).write_text(page.content(), encoding="utf-8")
                    manifest["captures"].append(
                        {
                            "path": name,
                            "sha256": file_sha256(run_dir / name),
                            "rows": count,
                            "collected_at_tashkent": pd.Timestamp.now(tz=TZ).isoformat(),
                            "url": page.url,
                        }
                    )
                    previous = count
                    button = page.locator('[data-testid="load-more"]')
                    if button.is_disabled():
                        break
                    button.click()
                else:
                    raise RuntimeError(f"archive not complete after {max_batches} batches")
                body = page.inner_text("body")
            finally:
                browser.close()
        match = re.search(r"of\s+(\d+)", body)
        if match is None or int(match.group(1)) != previous:
            raise RuntimeError(f"loaded {previous} rows but the page announces {match and match.group(1)}")
        final = manifest["captures"][-1]
        records = _records_from_html((run_dir / final["path"]).read_text(encoding="utf-8"))
        panel = _panel_from_records(
            records,
            source_url=url,
            raw_path=f"{run_dir.name}/{final['path']}",
            sha256=final["sha256"],
            collected_at=final["collected_at_tashkent"],
        )
        manifest.update(status="complete", finished_at_tashkent=pd.Timestamp.now(tz=TZ).isoformat())
        _write_manifest(run_dir, manifest)
        return panel
    except Exception as exc:
        manifest.update(
            status="failed",
            error_type=type(exc).__name__,
            error_message=str(exc),
            failed_at_tashkent=pd.Timestamp.now(tz=TZ).isoformat(),
        )
        _write_manifest(run_dir, manifest)
        raise


def replay_history(manifest_path):
    """Rebuild the panel from retained captures only (no browser, no network)."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"manifest status is {manifest.get('status')!r}, not 'complete'")
    captures = manifest.get("captures") or []
    if not captures:
        raise ValueError("manifest lists no captures")

    resolved = []
    for capture in captures:
        path = Path(capture["path"])
        full = path if path.is_absolute() else manifest_path.parent / path
        if not full.exists():
            raise ValueError(f"capture file missing: {full}")
        if file_sha256(full) != capture["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {full.name}: evidence was modified")
        resolved.append(full)

    final, final_path = captures[-1], resolved[-1]
    records = _records_from_html(final_path.read_text(encoding="utf-8"))
    if len(records) != int(final["rows"]):
        raise ValueError(f"capture has {len(records)} rows, manifest says {final['rows']}")
    raw_path = final["path"] if Path(final["path"]).is_absolute() else f"{manifest_path.parent.name}/{final['path']}"
    return _panel_from_records(
        records,
        source_url=final.get("url") or manifest.get("requested_url"),
        raw_path=raw_path,
        sha256=final["sha256"],
        collected_at=final["collected_at_tashkent"],
    )


# --------------------------------------------------------------------------- 7. figures
def make_figures(panel, predictions, outdir):
    """Save the six required PNG files (and the correlation CSVs); implemented in src/figures.py."""
    from src.figures import make_figures as _make

    return _make(panel, predictions, outdir)
