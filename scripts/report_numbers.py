"""Print, in Markdown, every number quoted in REPORT.md so it can be re-checked after a run.

    python scripts/report_numbers.py [outputs]
"""

import json
import sys
from pathlib import Path
# Print UTF-8 on every OS: a Windows console defaults to cp866/cp1251 and would fail on Cyrillic or Σ, √, ρ.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "outputs"  # project root
summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
dbc = json.loads((out / "database_checks.json").read_text(encoding="utf-8"))
tickers = pd.read_csv(out / "figures" / "summary_table.csv").set_index("product_id")["ticker"]

print("## Run\n")
print(f"- source: {summary['source']}; window {summary['window']['begin']} - {summary['window']['end']}")
print(f"- aligned trading days: {summary['aligned_days']}; rows per product: {summary['rows_per_product']}")
print(f"- excluded rows: {summary['excluded_rows']}; unexplained weekday gaps: {summary['unexplained_weekday_gaps']}")
print(f"- page totals reconcile with parsed rows: {summary['all_page_reconciliation_checks_ok']}")
print(f"- python {summary['python']}, numpy {summary['numpy']}, pandas {summary['pandas']}")
print(f"- database: {dbc}\n")

print("## Table 5.1 (parameters)\n")
train = pd.read_csv(out / "model_parameters_train.csv")
print("| product | n_train | p_ref | a | se(a) | b | se(b) | cond(cov) | at bound |\n|---|---|---|---|---|---|---|---|---|")
for r in train.itertuples():
    print(f"| {tickers[r.product_id]} | {r.n_train} | {r.p_ref_uzs:,.0f} | {r.a:,.0f} | {r.a_std_error:,.0f} | {r.b:.3f} | {r.b_std_error:.2f} | {r.covariance_condition_number:.1e} | {r.parameters_at_bounds} |")

print("\n## Table 5.2 (holdout errors, shares per day)\n")
print("| product | predictor | MAE | RMSE |\n|---|---|---|---|")
for pid, m in metrics["evaluation"].items():
    for key in ("curve_replay", "curve_exante", "last_value_baseline", "training_mean_baseline_supplementary"):
        print(f"| {tickers[pid]} | {key} | {m[key]['mae']:,.0f} | {m[key]['rmse']:,.0f} |")
    print(f"| {tickers[pid]} | baseline value (last training day) | {m['baseline_value_units']:,.0f} | |")

print("\n## Table 6.1 (scenarios, shares per day; constant over the four days)\n")
sc = pd.read_csv(out / "future_scenarios.csv")
wide = sc.pivot_table(index=["product_id", "interval_start"], columns="prediction_kind", values="predicted_units")
print(wide.round(0).to_string())

print("\n## Spearman (price_start vs sales_units, lag1_sales vs sales_units) and n\n")
for pid in tickers.index:
    corr = pd.read_csv(out / "figures" / f"correlation_spearman_{pid}.csv", index_col=0)
    n = pd.read_csv(out / "figures" / f"correlation_pair_counts_{pid}.csv", index_col=0)
    print(f"- {tickers[pid]}: price_start~sales {corr.loc['price_start', 'sales_units']:.2f} (n={n.loc['price_start', 'sales_units']}), "
          f"lag1_sales~sales {corr.loc['lag1_sales', 'sales_units']:.2f} (n={n.loc['lag1_sales', 'sales_units']})")
lag = pd.read_csv(out / "figures" / "lag_diagnostics.csv")
print("\n- lag-1 residual autocorrelation:", {tickers[r.product_id]: round(r.lag1_autocorrelation, 2) for r in lag.itertuples()})
