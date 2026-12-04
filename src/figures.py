"""Six exploration/diagnostic figures plus the tables behind them (called by project.make_figures).

Colour rules (dataviz skill, light surface): one categorical slot per product (blue / orange,
validated pair), neutral grey ink for observed values, blue-red diverging map with a grey midpoint
for correlations. Roles inside one panel (observed / fit / holdout / baseline / scenario) are
separated by line style and marker, never by colour alone. Every figure has a title that states
what is drawn; heavy-tailed volumes use a log axis and say so in the axis label.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # validated categorical slots 1-3 (light surface)
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#2a78d6", "#f0efec", "#e34948"])
DPI = 150

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "font.size": 9,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.6,
    }
)

CORR_VARIABLES = [
    "price_start",
    "price_change_pct",
    "sales_units",
    "lag1_sales",
    "is_weekend",
    "is_holiday",
    "rating_start",
    "review_count_start",
]


def _short(panel: pd.DataFrame) -> dict:
    """product_id -> short label (the ticker from product_name 'TICKER - issuer')."""
    names = panel.groupby("product_id")["product_name"].first()
    return {pid: name.split(" - ")[0] for pid, name in names.items()}


def _colors(panel: pd.DataFrame) -> dict:
    return {pid: SERIES[i] for i, pid in enumerate(sorted(panel["product_id"].unique()))}


def _save(fig, outdir: Path, name: str) -> str:
    path = Path(outdir) / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _dates(frame: pd.DataFrame, column: str = "interval_start"):
    return pd.to_datetime(frame[column].dt.tz_localize(None))


def analysis_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Panel plus two predictors known at the start of each day (previous change, previous sales)."""
    frame = panel.sort_values(["product_id", "interval_start"]).copy()
    grouped = frame.groupby("product_id")
    frame["price_change_pct"] = grouped["price_start"].pct_change(fill_method=None) * 100.0
    frame["lag1_sales"] = grouped["sales_units"].shift(1)
    return frame


def correlation_tables(panel: pd.DataFrame):
    """Spearman matrix and pairwise-complete counts per product; constant columns give NaN."""
    frame = analysis_frame(panel)
    matrices, counts = {}, {}
    for pid, group in frame.groupby("product_id"):
        data = group[CORR_VARIABLES].astype("float64")
        present = data.notna().astype(int)
        counts[pid] = present.T @ present
        matrices[pid] = data.corr(method="spearman", min_periods=5)
    return matrices, counts


def summary_table(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, g in panel.sort_values("interval_start").groupby("product_id"):
        rows.append(
            {
                "product_id": pid,
                "ticker": g["product_name"].iloc[0].split(" - ")[0],
                "n_intervals": len(g),
                "first_interval": g["interval_start"].iloc[0].date().isoformat(),
                "last_interval": g["interval_start"].iloc[-1].date().isoformat(),
                "total_units": int(g["sales_units"].sum()),
                "units_mean": float(g["sales_units"].mean()),
                "units_median": float(g["sales_units"].median()),
                "units_min": int(g["sales_units"].min()),
                "units_max": int(g["sales_units"].max()),
                "price_min": float(g["price_start"].min()),
                "price_max": float(g["price_start"].max()),
                "price_cv": float(g["price_start"].std(ddof=1) / g["price_start"].mean()),
                "price_missing_pct": float(g["price_start"].isna().mean() * 100),
                "rating_missing_pct": float(g["rating_start"].isna().mean() * 100),
                "reviews_missing_pct": float(g["review_count_start"].isna().mean() * 100),
                "weekend_days": int(g["is_weekend"].sum()),
                "holiday_days": int(g["is_holiday"].sum()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def _grid_axes(panel, ncols, height=3.2, width=12):
    pids = sorted(panel["product_id"].unique())
    fig, axes = plt.subplots(len(pids), ncols, figsize=(width, height * len(pids)), squeeze=False)
    return fig, axes, pids


def fig_sales(panel, outdir):
    colors, names = _colors(panel), _short(panel)
    fig, axes, pids = _grid_axes(panel, 1, height=3.0, width=10)
    for ax, pid in zip(axes[:, 0], pids):
        g = panel[panel["product_id"] == pid].sort_values("interval_start")
        ax.bar(_dates(g), g["sales_units"], color=colors[pid], width=0.8)
        ax.set_title(f"{names[pid]}: units sold (shares traded) per trading day")
        ax.set_ylabel("shares per day")
    axes[-1, 0].tick_params(axis="x", rotation=30)
    fig.suptitle("Figure 1. Interval sales over time (gaps = closed days)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, outdir, "sales.png")


def fig_prices(panel, outdir):
    colors, names = _colors(panel), _short(panel)
    fig, axes, pids = _grid_axes(panel, 1, height=3.0, width=10)
    for ax, pid in zip(axes[:, 0], pids):
        g = panel[panel["product_id"] == pid].sort_values("interval_start")
        ax.plot(_dates(g), g["price_start"], color=colors[pid], marker="o", ms=3.5)
        ax.set_title(f"{names[pid]}: start-of-day price (previous close)")
        ax.set_ylabel("UZS")
    axes[-1, 0].tick_params(axis="x", rotation=30)
    fig.suptitle("Figure 2. Prices known at the start of each interval", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, outdir, "prices.png")


def fig_reviews(panel, outdir):
    """Rating (1-5 scale) and review count (integer count) in separate panels; missing days are marked."""
    colors, names = _colors(panel), _short(panel)
    fig, axes, pids = _grid_axes(panel, 2, height=3.0, width=12)
    for row, pid in enumerate(pids):
        g = panel[panel["product_id"] == pid].sort_values("interval_start")
        x = _dates(g)
        for col, (field, label, limits) in enumerate((("rating_start", "rating (1-5 scale)", (0.5, 5.5)), ("review_count_start", "review count (reviews)", None))):
            ax = axes[row, col]
            values = g[field]
            ax.plot(x, values, color=colors[pid], marker="o", ms=3.5)
            if limits:
                ax.set_ylim(*limits)
            else:
                ax.set_ylim(0, max(10.0, float(values.max()) * 1.1) if values.notna().any() else 10)
            missing = values.isna()
            ax.plot(x[missing.to_numpy()], np.zeros(int(missing.sum())), transform=ax.get_xaxis_transform(), marker="|", ls="", color=MUTED, ms=7)
            share = 100.0 * float(missing.mean())
            ax.set_title(f"{names[pid]}: {label}, {share:.0f}% missing")
            if values.notna().sum() == 0:
                ax.text(0.5, 0.55, "not published by the source - kept missing, never zero", transform=ax.transAxes, ha="center", fontsize=9, color=INK2)
    for ax in axes[-1]:
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Figure 3. Rating and review count start-of-interval values (| = missing day)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, outdir, "reviews.png")


def fig_price_sales(panel, outdir):
    colors, names = _colors(panel), _short(panel)
    pids = sorted(panel["product_id"].unique())
    groups = [("Monday", [0], "o"), ("Tue-Thu", [1, 2, 3], "s"), ("Fri-Sun", [4, 5, 6], "^")]
    fig, axes = plt.subplots(1, len(pids), figsize=(6 * len(pids), 4.2), squeeze=False)
    for ax, pid in zip(axes[0], pids):
        g = panel[panel["product_id"] == pid]
        weekday = g["interval_start"].dt.weekday
        for label, days, marker in groups:  # colour = product; weekday group = marker shape
            sub = g[weekday.isin(days)]
            if len(sub):
                ax.scatter(sub["price_start"], sub["sales_units"], s=34, color=colors[pid], marker=marker, alpha=0.9, edgecolor=SURFACE, linewidth=0.8, label=f"{label} (n={len(sub)})")
        if (g["sales_units"] > 0).all():
            ax.set_yscale("log")
        ax.set_xlabel("start-of-day price, UZS")
        ax.set_ylabel("units sold per day (log scale)")
        ax.set_title(f"{names[pid]}")
        ax.legend(loc="best")
    fig.suptitle("Figure 4. Price versus units sold by weekday group (is_weekend is 0 on every trading day)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, outdir, "price_sales.png")


def _heatmap(ax, matrix, title):
    values = matrix.to_numpy(dtype="float64")
    shown = np.ma.masked_invalid(values)
    cmap = DIVERGING.with_extremes(bad="#ffffff")
    image = ax.imshow(shown, cmap=cmap, vmin=-1, vmax=1)
    labels = list(matrix.columns)
    ax.set_xticks(range(len(labels)), labels=labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(values):
        if np.isnan(v):
            ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color=MUTED)
        else:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="#ffffff" if abs(v) > 0.6 else INK)
    ax.set_title(title)
    return image


def fig_correlations(panel, outdir):
    names = _short(panel)
    matrices, counts = correlation_tables(panel)
    pids = sorted(matrices)
    fig, axes = plt.subplots(len(pids), 2, figsize=(13, 5.4 * len(pids)), squeeze=False, layout="constrained")
    for row, pid in enumerate(pids):
        image = _heatmap(axes[row, 0], matrices[pid], f"{names[pid]}: Spearman correlation (blank = constant or missing)")
        count = counts[pid].astype(float)
        axes[row, 1].imshow(count.to_numpy(), cmap=LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#0d366b"]), vmin=0)
        labels = list(count.columns)
        axes[row, 1].set_xticks(range(len(labels)), labels=labels, rotation=40, ha="right")
        axes[row, 1].set_yticks(range(len(labels)), labels=labels)
        axes[row, 1].grid(False)
        top = max(float(count.to_numpy().max()), 1.0)
        for (i, j), v in np.ndenumerate(count.to_numpy()):
            axes[row, 1].text(j, i, f"{int(v)}", ha="center", va="center", fontsize=7, color="#ffffff" if v > 0.6 * top else INK)
        axes[row, 1].set_title(f"{names[pid]}: pairwise non-missing sample size")
    fig.colorbar(image, ax=axes[:, 0], location="bottom", shrink=0.5, aspect=40, label="Spearman rho")
    fig.suptitle("Figure 5. Within-product rank correlations and the number of day pairs behind each cell", x=0.01, ha="left", fontweight="bold")
    return _save(fig, outdir, "correlations.png")


def lag_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Lag-1 autocorrelation and Durbin-Watson of the training residuals (empty if none are present)."""
    columns = ["product_id", "n_residuals", "lag1_autocorrelation", "durbin_watson"]
    rows = []
    if "prediction_kind" in predictions.columns:
        training = predictions[predictions["prediction_kind"] == "training_fit"]
        for pid, g in training.groupby("product_id"):
            r = (g.sort_values("interval_start")["sales_units"] - g.sort_values("interval_start")["predicted_units"]).to_numpy(dtype="float64")
            lag1 = float(np.corrcoef(r[1:], r[:-1])[0, 1]) if len(r) > 3 and r.std() > 0 else float("nan")
            dw = float(np.sum(np.diff(r) ** 2) / np.sum(r**2)) if np.sum(r**2) > 0 else float("nan")
            rows.append({"product_id": pid, "n_residuals": len(r), "lag1_autocorrelation": lag1, "durbin_watson": dw})
    return pd.DataFrame(rows, columns=columns)


def fig_forecast_residuals(panel, predictions, outdir):
    """One figure per the course contract: fit, holdout, baseline, scenarios, then residual diagnostics."""
    colors, names = _colors(panel), _short(panel)
    pids = sorted(panel["product_id"].unique())
    preds = predictions.copy()
    preds["residual"] = preds["sales_units"] - preds["predicted_units"]
    diag = lag_diagnostics(preds).set_index("product_id")
    kinds = preds["prediction_kind"] if "prediction_kind" in preds.columns else pd.Series("conditional_holdout_replay", index=preds.index)
    fig = plt.figure(figsize=(14, 9.2 * len(pids)), layout="constrained")
    grid = fig.add_gridspec(2 * len(pids), 3, height_ratios=[1.7, 1.0] * len(pids))
    for k, pid in enumerate(pids):
        color = colors[pid]
        g = panel[panel["product_id"] == pid].sort_values("interval_start")
        p = preds[(preds["product_id"] == pid)]
        kind = kinds[p.index]
        part = {name: p[kind == name].sort_values("interval_start") for name in kind.unique()}
        fit = part.get("training_fit", p.iloc[0:0])
        hold = part.get("conditional_holdout_replay", p.iloc[0:0])
        futures = {name: frame for name, frame in part.items() if str(name).startswith("future")}

        ax = fig.add_subplot(grid[2 * k, :])
        ax.plot(_dates(g), g["sales_units"], color=INK2, marker="o", ms=3.2, lw=1.0, label="observed")
        if len(fit):
            ax.plot(_dates(fit), fit["predicted_units"], color=color, lw=2.0, label="training fit")
        if len(hold):
            ax.plot(_dates(hold), hold["predicted_units"], color=color, marker="D", ms=6, lw=1.4, label="holdout replay (realised prices)")
            if "baseline_units" in hold.columns:
                ax.plot(_dates(hold), hold["baseline_units"], color=INK2, ls="--", lw=1.6, label="baseline: last training value")
        styles = {"future_base": ("o", "-", "future: base price"), "future_changed_price": ("s", ":", "future: changed price")}
        for name, frame in futures.items():
            marker, ls, label = styles.get(name, ("o", "-", name))
            if "range_low" in frame.columns and name == "future_base":
                ax.fill_between(_dates(frame), frame["range_low"], frame["range_high"], color=color, alpha=0.15, label="scenario range (10-90% of training actual/fitted)")
            ax.plot(_dates(frame), frame["predicted_units"], color=color, marker=marker, ms=5, lw=1.8, ls=ls, label=label)
        ax.set_yscale("log")
        top = ax.get_ylim()[1]
        if len(hold):
            cut = _dates(hold).iloc[0] - pd.Timedelta(hours=12)
            ax.axvline(cut, color=MUTED, lw=1.0, ls="-.")
            ax.text(cut - pd.Timedelta(days=1), top, "training |", ha="right", va="top", fontsize=8, color=INK2)
            ax.text(cut + pd.Timedelta(hours=6), top, "holdout", ha="left", va="top", fontsize=8, color=INK2)
        if futures:
            first = _dates(next(iter(futures.values()))).iloc[0] - pd.Timedelta(hours=12)
            ax.axvline(first, color=MUTED, lw=1.0, ls="-.")
            ax.text(first + pd.Timedelta(hours=6), top, "scenarios", ha="left", va="top", fontsize=8, color=INK2)
        ax.set_ylabel("units per day (log scale)")
        ax.set_title(f"{names[pid]}: observed, fit, holdout, baseline and scenarios")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)

        resid_train = fit.dropna(subset=["residual"]) if len(fit) else fit
        resid_hold = hold.dropna(subset=["residual"]) if len(hold) else hold
        a1, a2, a3 = (fig.add_subplot(grid[2 * k + 1, j]) for j in range(3))
        if len(resid_train):
            a1.scatter(resid_train["predicted_units"], resid_train["residual"], s=22, color=color, label="training")
        if len(resid_hold):
            a1.scatter(resid_hold["predicted_units"], resid_hold["residual"], s=40, color=color, marker="D", edgecolor=INK, linewidth=0.8, label="holdout")
        a1.axhline(0, color=MUTED, lw=1.0)
        a1.set_xlabel("fitted units")
        a1.set_ylabel("actual - fitted")
        a1.set_title(f"{names[pid]}: residuals vs fitted")
        a1.legend()
        if len(resid_train):
            a2.vlines(_dates(resid_train), 0, resid_train["residual"], color=color, lw=1.6)
        if len(resid_hold):
            a2.vlines(_dates(resid_hold), 0, resid_hold["residual"], color=INK2, lw=2.4)
        a2.axhline(0, color=MUTED, lw=1.0)
        a2.set_title(f"{names[pid]}: residuals over time (grey = holdout)")
        a2.tick_params(axis="x", rotation=30)
        r = resid_train["residual"].to_numpy(dtype="float64") if len(resid_train) else np.array([])
        if len(r) > 1:
            a3.scatter(r[:-1], r[1:], s=22, color=color)
        a3.axhline(0, color=MUTED, lw=0.8)
        a3.axvline(0, color=MUTED, lw=0.8)
        a3.set_xlabel("residual on day t-1")
        a3.set_ylabel("residual on day t")
        lag = diag["lag1_autocorrelation"].get(pid, float("nan")) if len(diag) else float("nan")
        a3.set_title(f"{names[pid]}: lag-1 residual plot (r = {lag:.2f})")
    fig.suptitle("Figure 6. Fit, untouched holdout, scenarios and residual diagnostics (dash-dot lines = boundaries)", x=0.01, ha="left", fontweight="bold")
    return _save(fig, outdir, "forecast_residuals.png")


def make_figures(panel, predictions, outdir):
    """Write six PNGs (sales, prices, reviews, price_sales, correlations, forecast_residuals) and the tables behind them."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    panel = panel.sort_values(["product_id", "interval_start"]).reset_index(drop=True)
    if "prediction_kind" not in predictions.columns:
        predictions = predictions.assign(prediction_kind="conditional_holdout_replay")
    paths = [
        fig_sales(panel, outdir),
        fig_prices(panel, outdir),
        fig_reviews(panel, outdir),
        fig_price_sales(panel, outdir),
        fig_correlations(panel, outdir),
        fig_forecast_residuals(panel, predictions, outdir),
    ]
    matrices, counts = correlation_tables(panel)
    for pid in matrices:
        matrices[pid].to_csv(outdir / f"correlation_spearman_{pid}.csv")
        counts[pid].to_csv(outdir / f"correlation_pair_counts_{pid}.csv")
    summary_table(panel).to_csv(outdir / "summary_table.csv", index=False)
    lag_diagnostics(predictions).to_csv(outdir / "lag_diagnostics.csv", index=False)
    return paths
