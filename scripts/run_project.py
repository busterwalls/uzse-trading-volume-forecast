"""A small orchestrator. Complete src/project.py before running."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import project


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765/")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--replay-manifest", help="Use retained raw evidence without a browser/network visit")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    panel = project.replay_history(args.replay_manifest) if args.replay_manifest else project.collect_history(args.url, out / "raw")
    engine = project.create_store(out / "project.sqlite")
    try:
        first = project.store_panel(engine, panel)
        replay = project.store_panel(engine, panel)
        data = project.extract_panel(engine)
        train, test = project.split_panel(data)
        rows = []
        metrics = {}
        for pid, history in train.groupby("product_id"):
            fit = project.fit_sales_curve(history)
            held = test[test.product_id == pid].copy()
            held["predicted_units"] = project.predict_sales(held, fit)
            held["prediction_kind"] = "conditional_holdout_replay"
            held["baseline_units"] = float(history.sales_units.iloc[-1])
            metrics[pid] = {"curve": project.regression_metrics(held.sales_units, held.predicted_units), "last_value": project.regression_metrics(held.sales_units, held.baseline_units)}
            rows.append(held)
        predictions = pd.concat(rows, ignore_index=True)
        data.to_csv(out / "panel.csv", index=False)
        predictions.to_csv(out / "holdout_predictions.csv", index=False)
        (out / "metrics.json").write_text(json.dumps({"load": first, "replay": replay, "regression": metrics}, indent=2))
        project.make_figures(data, predictions, out / "figures")
        # Add the genuinely future scenario and project-specific extraction adapters here.
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
