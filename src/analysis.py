"""Modelling steps used by scripts/run_uzse.py (kept separate so each step can be tested alone).

Order: evaluate_holdout() -> refit on everything -> build_scenarios() -> predictions table.
The long `predictions` table has one row per (product, interval, prediction_kind); the figures
module reads only that table and the panel.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src import project, uzse

MODEL = "two_parameter"  # a * ratio**(-b): the weekend flag is constant 0 on an exchange (see REPORT section 5)
PRICE_CHANGE = uzse.CONFIG["changed_price_scenario"]  # changed-price scenario, e.g. -0.05 = every scenario price 5 % below the last close
FUTURE_INTERVALS = uzse.CONFIG["future_intervals"]  # trading days forecast after the data cutoff


def numpy_metrics(actual, predicted) -> dict:
    """Independent check of MAE and RMSE with plain NumPy (no scikit-learn)."""
    error = np.asarray(actual, dtype="float64") - np.asarray(predicted, dtype="float64")
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(math.sqrt(np.mean(error**2))), "n": int(error.size)}


def parameter_row(pid: str, fit: dict) -> dict:
    """Flatten one fit into a table row (parameters, standard errors, diagnostics, settings)."""
    cov = np.asarray(fit["covariance"], dtype="float64")
    se = np.sqrt(np.clip(np.diag(cov), 0, None)) if np.isfinite(cov).all() else np.full(len(fit["parameters"]), np.nan)
    row = {
        "product_id": pid,
        "model": fit["model"],
        "n_train": fit["n_train"],
        "p_ref_uzs": fit["p_ref"],
        "price_min": fit["price_min"],
        "price_max": fit["price_max"],
        "covariance_condition_number": fit["condition_number"],
        "optimizer_warnings": "; ".join(fit["warnings"]) or "none",
        "residual_rmse_train": float(np.sqrt(np.mean(np.square(fit["residuals"])))),
    }
    at_bound = []
    for name, value, error, start, low, high in zip(
        ("a", "b", "c"), fit["parameters"], se, fit["start_values"], fit["lower_bounds"], fit["upper_bounds"]
    ):
        if abs(value - low) < 1e-6 or abs(value - high) < 1e-6:
            at_bound.append(name)
        row.update({f"{name}": value, f"{name}_std_error": float(error), f"{name}_start": start, f"{name}_lower": low, f"{name}_upper": high})
    row["parameters_at_bounds"] = ",".join(at_bound) or "none"
    return row


def evaluate_holdout(data: pd.DataFrame, test_intervals: int = 4):
    """Chronological split, one fit per product on training rows only, evaluation on the untouched tail.

    Returns (train, test, fits, predictions, metrics, parameter_table).
    The baseline (last training value carried forward) is fixed before any holdout error is computed.
    """
    train, test = project.split_panel(data, test_intervals)
    fits, rows, metrics, parameters = {}, [], {}, []
    for pid, history in train.groupby("product_id"):
        history = history.sort_values("interval_start")
        fit = project.fit_sales_curve(history, model=MODEL)
        fits[pid] = fit
        parameters.append(parameter_row(pid, fit))
        base_cols = ["product_id", "interval_start", "interval_end", "price_start", "sales_units"]

        fitted = history[base_cols].copy()
        fitted["predicted_units"] = fit["fitted"]
        fitted["baseline_units"] = np.nan
        fitted["prediction_kind"] = "training_fit"

        held = test[test["product_id"] == pid].sort_values("interval_start")
        last_value = float(history["sales_units"].iloc[-1])  # baseline fixed from training only
        training_mean = float(history["sales_units"].mean())  # supplementary baseline

        replay = held[base_cols].copy()
        replay["predicted_units"] = project.predict_sales(held, fit)
        replay["baseline_units"] = last_value
        replay["prediction_kind"] = "conditional_holdout_replay"  # uses the realised start-of-day prices

        # ex ante variant: the price is frozen at the cutoff (the close known when the holdout opens)
        frozen = held.copy()
        frozen["price_start"] = float(held["price_start"].iloc[0])
        exante = held[base_cols].copy()
        exante["price_start"] = frozen["price_start"].to_numpy()
        exante["predicted_units"] = project.predict_sales(frozen, fit)
        exante["baseline_units"] = last_value
        exante["prediction_kind"] = "exante_frozen_price"

        y = held["sales_units"].to_numpy(dtype="float64")
        entry = {}
        for label, frame in (("curve_replay", replay), ("curve_exante", exante)):
            entry[label] = project.regression_metrics(y, frame["predicted_units"])
            entry[label]["numpy_check"] = numpy_metrics(y, frame["predicted_units"])
        entry["last_value_baseline"] = project.regression_metrics(y, np.full_like(y, last_value))
        entry["last_value_baseline"]["numpy_check"] = numpy_metrics(y, np.full_like(y, last_value))
        entry["training_mean_baseline_supplementary"] = project.regression_metrics(y, np.full_like(y, training_mean))
        entry["baseline_value_units"] = last_value
        entry["training_mean_units"] = training_mean
        entry["curve_beats_last_value_mae"] = bool(entry["curve_replay"]["mae"] < entry["last_value_baseline"]["mae"])
        entry["curve_beats_last_value_rmse"] = bool(entry["curve_replay"]["rmse"] < entry["last_value_baseline"]["rmse"])
        metrics[pid] = entry
        rows.extend([fitted, replay, exante])
    predictions = pd.concat(rows, ignore_index=True)
    predictions["residual"] = predictions["sales_units"] - predictions["predicted_units"]
    return train, test, fits, predictions, metrics, pd.DataFrame(parameters)


def next_trading_days(last_day: date, n: int) -> list[date]:
    """Next n weekdays after last_day that are not on the documented holiday list."""
    days, day = [], last_day
    while len(days) < n:
        day += timedelta(days=1)
        if day.weekday() < 5 and day not in uzse.OFFICIAL_HOLIDAYS:
            days.append(day)
    return days


def build_scenarios(data: pd.DataFrame, last_closes: dict, origin: pd.Timestamp, n: int = FUTURE_INTERVALS, price_change: float = PRICE_CHANGE):
    """Refit on ALL observed rows and forecast the next n trading days under two scenarios.

    origin:        the data cutoff (end of the last observed interval); all inputs are known by then;
    base:          every scenario price equals the last observed close (known at the origin);
                   last_closes maps product_id -> that close, taken from the raw daily table;
    changed_price: the same prices times (1 + price_change).
    range_low/high = prediction x the 10th / 90th percentile of the final fit's training
    actual/fitted ratio: a transparent scenario range for heavy-tailed volumes, NOT a prediction
    interval and NOT derived from parameter covariance.
    """
    rows, parameters = [], []
    for pid, history in data.groupby("product_id"):
        history = history.sort_values("interval_start")
        fit = project.fit_sales_curve(history, model=MODEL)
        parameters.append(parameter_row(pid, fit))
        last_close = float(last_closes[pid])  # the last observed close = price_start of the next trading day
        ratio = (fit["fitted"] + fit["residuals"]) / fit["fitted"]  # training actual / fitted
        ratio_low, ratio_high = (float(q) for q in np.quantile(ratio, [0.10, 0.90]))
        last_day = history["interval_start"].iloc[-1].date()
        for day in next_trading_days(last_day, n):
            weekend, holiday = uzse.day_flags(day)
            for scenario, factor in (("future_base", 1.0), ("future_changed_price", 1.0 + price_change)):
                price = last_close * factor
                frame = pd.DataFrame({"price_start": [price], "is_weekend": [weekend]})
                predicted = float(project.predict_sales(frame, fit)[0])
                rows.append(
                    {
                        "product_id": pid,
                        "interval_start": uzse._stamp(day),
                        "interval_end": uzse._stamp(day + timedelta(days=1)),
                        "prediction_kind": scenario,
                        "origin_timestamp": origin.isoformat(),
                        "price_start": price,
                        "rating_start": np.nan,
                        "is_weekend": weekend,
                        "is_holiday": holiday,
                        "sales_units": np.nan,
                        "predicted_units": predicted,
                        "baseline_units": np.nan,
                        "range_low": predicted * ratio_low,
                        "range_high": predicted * ratio_high,
                        "assumption": "price_start = last observed close"
                        if scenario == "future_base"
                        else f"price_start = last observed close x {1.0 + price_change:.2f}",
                    }
                )
    out = pd.DataFrame(rows)
    return out, pd.DataFrame(parameters)
