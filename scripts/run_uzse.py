"""Raw browser evidence -> database -> figures -> evaluation -> scenarios, for the UZSE project.

  python scripts/run_uzse.py                                   # live Playwright collection, window from config/project.json
  python scripts/run_uzse.py --months 2                        # rolling window of another length
  python scripts/run_uzse.py --begin 24.08.2026 --end 20.11.2026   # one exact window (reproduces the pilot numbers)
  python scripts/run_uzse.py --replay-manifest outputs/raw/run_.../manifest.json   # no browser, no network

Everything the report quotes is written under --output (default outputs/).
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Print UTF-8 on every OS: a Windows console defaults to cp866/cp1251 and would fail on Cyrillic or Σ, √, ρ.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from src import analysis, project, uzse  # noqa: E402


def jsonable(value):
    """json.dumps helper for numpy / pandas scalars."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialise {type(value)}")


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, default=jsonable, ensure_ascii=False), encoding="utf-8")


def fresh_database_path(out) -> Path:
    """Path of the SQLite file for this run.

    The database is derived data: it is rebuilt from the raw evidence of this run and never merged with an older
    run (a rolling window moves every day, so an old file would add days that are not in this window).
    """
    path = Path(out) / "project.sqlite"
    try:
        path.unlink(missing_ok=True)
    except PermissionError as exc:
        raise SystemExit(f"{path} is in use: close the notebook or any database viewer and run again") from exc
    return path


def database_stage(panel, out):
    """Load into SQLite, prove idempotency and rollback, reconcile SQL against pandas."""
    engine = project.create_store(fresh_database_path(out))
    try:
        first = project.store_panel(engine, panel)
        replay = project.store_panel(engine, panel)

        bad = panel.copy()
        bad.loc[bad.index[-1], "sales_units"] = int(bad["sales_units"].iloc[-1]) + 1  # contradicts a stored fact
        try:
            project.store_panel(engine, bad)
            rollback = "NOT REJECTED"
        except ValueError as exc:
            rollback = f"rejected: {exc}"

        data = project.extract_panel(engine)
        aggregates = project.store_aggregates(engine)
        pandas_totals = panel.groupby("product_id")["sales_units"].agg(["count", "sum"]).reset_index()
        merged = aggregates.merge(pandas_totals, on="product_id")
        reconciled = bool(
            (merged["n_observations"] == merged["count"]).all() and (merged["total_units"] == merged["sum"]).all()
        )
        aggregates.to_csv(out / "db_aggregates.csv", index=False)
        checks = {
            "first_load": first,
            "replay_load": replay,
            "invalid_batch": rollback,
            "rows_in_database": int(len(data)),
            "rows_in_clean_panel": int(len(panel)),
            "database_matches_panel_counts_and_totals": reconciled,
            "extracted_equals_panel": bool(
                data[project.COLUMNS].reset_index(drop=True).equals(panel[project.COLUMNS].reset_index(drop=True))
            ),
        }
        return engine, data, checks
    except Exception:
        engine.dispose()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "outputs"))  # project root, whatever the working dir
    parser.add_argument("--replay-manifest", help="rebuild from retained raw evidence (no browser, no network)")
    parser.add_argument("--months", type=int, help="rolling window: this many months back from yesterday")
    parser.add_argument("--begin", help="fixed window start DD.MM.YYYY (needs --end)")
    parser.add_argument("--end", help="fixed window end DD.MM.YYYY (needs --begin)")
    args = parser.parse_args()
    if args.replay_manifest and (args.months is not None or args.begin or args.end):
        parser.error("window options belong to a live run; a replay uses the window stored in the manifest")
    if bool(args.begin) != bool(args.end):
        parser.error("--begin and --end must be given together")
    if args.begin and args.months is not None:
        parser.error("use either --months (rolling) or --begin/--end (fixed), not both")
    try:
        if args.begin:
            window_choice = uzse.Window.fixed(args.begin, args.end)
        elif args.months is not None:
            window_choice = uzse.Window.rolling(args.months)
        else:
            window_choice = uzse.default_window()
    except ValueError as exc:
        parser.error(str(exc))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # 1. evidence
    if args.replay_manifest:
        panel_raw, raw_table, checks = uzse.replay_uzse(args.replay_manifest)
        run_label = f"replay of {args.replay_manifest}"
    else:
        panel_raw, raw_table, checks, run_dir = uzse.collect_uzse(out / "raw", window=window_choice)
        run_label = f"live Playwright collection {run_dir.name}"
    # the window actually requested is whatever the manifest recorded (a rolling window is resolved from the clock)
    manifest_path = Path(args.replay_manifest) if args.replay_manifest else run_dir / "manifest.json"
    window = json.loads(manifest_path.read_text(encoding="utf-8"))["requested_window"]
    print(f"window: {window['begin']} - {window['end']} ({window.get('mode', 'fixed')})")
    raw_table.to_csv(out / "raw_daily_table.csv", index=False)
    checks.to_csv(out / "page_reconciliation.csv", index=False)

    # 2. calendar audit, alignment, validation
    dates = {t: set(g["trade_date"]) for t, g in raw_table.groupby("ticker")}
    audit = uzse.calendar_audit(dates, window["begin"], window["end"])
    audit.to_csv(out / "calendar_audit.csv", index=False)
    aligned, excluded = uzse.align_common_days(panel_raw)
    excluded.to_csv(out / "excluded_rows.csv", index=False)
    panel = project.validate_panel(aligned, min_intervals=uzse.CONFIG["min_intervals_per_product"])
    panel.to_csv(out / "panel_clean.csv", index=False)

    # 3. database
    engine, data, db_checks = database_stage(panel, out)
    try:
        for kind, count in excluded.groupby("reason").size().items():
            project.log_audit_event(engine, "alignment_exclusion", f"{count} rows: {kind}")
        gaps = audit[audit["status"] == "unexplained_weekday_gap"]
        project.log_audit_event(engine, "calendar_audit", f"{len(gaps)} unexplained weekday gaps")

        # 4. evaluation and scenarios
        train, test, fits, predictions, metrics, parameters = analysis.evaluate_holdout(data, test_intervals=uzse.CONFIG["test_intervals"])
        last_day = {pid: g["interval_start"].max() for pid, g in data.groupby("product_id")}
        last_closes = {}
        for isin, group in raw_table.groupby("isin"):
            on_last_day = group[group["trade_date"] == last_day[isin].date()]
            last_closes[isin] = float(on_last_day["close"].iloc[0])
        # forecast origin = the data cutoff: the end of the last observed interval. Every input of the scenarios
        # is known at that moment; the capture itself may happen later (its time is stored separately).
        origin = data["interval_end"].max()
        captured_at = data["collected_at_tashkent"].max()
        scenarios, final_parameters = analysis.build_scenarios(data, last_closes, origin)
        scenarios["origin_timestamp"] = origin.isoformat()
        scenarios["data_captured_at"] = captured_at.isoformat()
        holiday_warning = uzse.holiday_coverage_note(scenarios["interval_start"].max().date())
        if holiday_warning:
            print(f"WARNING: {holiday_warning}")
        all_predictions = pd.concat([predictions, scenarios], ignore_index=True)
        all_predictions.to_csv(out / "predictions_all.csv", index=False)
        predictions[predictions["prediction_kind"] != "training_fit"].to_csv(out / "holdout_predictions.csv", index=False)
        scenarios.to_csv(out / "future_scenarios.csv", index=False)
        parameters.to_csv(out / "model_parameters_train.csv", index=False)
        final_parameters.to_csv(out / "model_parameters_final_refit.csv", index=False)
        split = pd.concat([train.assign(part="train"), test.assign(part="holdout")])
        split.groupby(["product_id", "part"]).agg(
            n=("interval_start", "size"), first=("interval_start", "min"), last=("interval_start", "max")
        ).reset_index().to_csv(out / "split_table.csv", index=False)

        # 5. figures
        figure_paths = project.make_figures(data, all_predictions, out / "figures")

        # 6. optional classifier (above/below training-median sales)
        classification = project.classify_demand(train, test)
        classification["predictions"].to_csv(out / "classification_predictions.csv", index=False)

        write_json(out / "database_checks.json", db_checks)
        write_json(out / "metrics.json", {"evaluation": metrics, "classification": classification["metrics"]})
        write_json(
            out / "run_summary.json",
            {
                "source": run_label,
                "attribution": uzse.ATTRIBUTION,
                "window": window,
                "forecast_origin": origin.isoformat(),
                "data_captured_at": captured_at.isoformat(),
                "rows_per_product": data.groupby("product_id").size().to_dict(),
                "aligned_days": int(data["interval_start"].nunique()),
                "excluded_rows": int(len(excluded)),
                "all_page_reconciliation_checks_ok": bool(checks["ok"].all()),
                "holiday_list_warning": holiday_warning,
                "unexplained_weekday_gaps": audit.loc[audit["status"] == "unexplained_weekday_gap", "date"].tolist(),
                "figures": [Path(p).name for p in figure_paths],
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
        )
        print(json.dumps(db_checks, indent=2, default=jsonable))
        print(json.dumps({pid: {k: v for k, v in m.items() if k in ("curve_replay", "last_value_baseline", "curve_exante")} for pid, m in metrics.items()}, indent=2, default=jsonable))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
