"""Top-N shares of UZSE: find them on the site, collect 3 months, forecast, and give a statistical signal.

Extra tool, separate from the graded two-security pipeline (scripts/run_uzse.py, REPORT.md).
Nothing is hard-coded: the list of shares is read from the site's quotation list every run.

    python scripts/top40_forecast.py                          # live: site -> top 40 by turnover -> forecasts
    python scripts/top40_forecast.py --top 20 --months 2
    python scripts/top40_forecast.py --replay-manifest outputs_top40/run_<time>/manifest.json   # offline

Steps
  1. open https://www.uzse.uz/isu_infos/ (quotation list) and read every share ISIN linked there;
  2. for every ISIN: the same Playwright interaction as the main project (src/uzse.py::_capture_one),
     save the page (SHA-256 in manifest.json), parse it and run the same page checks;
  3. rank by total turnover (UZS) in the window and keep the top N;
  4. per share: (a) volume - curve_fit on training days vs the last-value baseline on the last 4 trading days,
     then a 4-day forecast refit on all days (src/analysis.py); (b) price - daily returns, t-test,
     Wilcoxon test, Bayesian P(rise) (Hogg-Tanis-Zimmerman 6.8, 7.1, 8.1, 8.4);
  5. signal, by a rule fixed BEFORE looking at the results (Bonferroni, Hogg 9.3: alpha = 0.05 / N):
       BUY*  - mean daily return > 0 and BOTH the t-test and the Wilcoxon test are significant at 0.05 / N;
       SELL* - the same with mean < 0;
       HOLD  - otherwise (no statistical evidence of a trend);
       LOW DATA - fewer than 20 trading days in the window.
     * a statistical description of the past window, NOT investment advice. With about 60 days and a
       daily volatility of 1-5 % most shares are expected to get HOLD.
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Print UTF-8 on every OS: a Windows console defaults to cp866/cp1251 and would fail on Cyrillic.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import analysis, project, uzse  # noqa: E402

LISTING_URL = "https://www.uzse.uz/isu_infos/"
ISIN_LINK = re.compile(r"isu_infos/STK/?\?(?:[^\"'<>]*?&(?:amp;)?)?isu_cd=(UZ[0-9A-Z]{10})")
MIN_DAYS = uzse.CONFIG["min_intervals_per_product"]  # 20
TEST_DAYS = uzse.CONFIG["test_intervals"]  # 4
ALPHA = 0.05


# --------------------------------------------------------------------------- 1. discovery
def isins_from_listing(html: str) -> list[str]:
    """Every share ISIN linked from a page, in page order, without duplicates (shares only: /STK links)."""
    seen, out = set(), []
    for isin in ISIN_LINK.findall(html):
        if isin not in seen:
            seen.add(isin)
            out.append(isin)
    return out


# --------------------------------------------------------------------------- 2. collection
def collect_all(run_dir: Path, isins: list[str], begin: str, end: str, *, timeout_ms: int, delay: float, log: list):
    """Capture every ISIN; a share that fails is recorded with its reason and skipped, never invented."""
    from playwright.sync_api import sync_playwright

    captures = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(**project._launch_options())
        try:
            context = browser.new_context(locale="ru-RU", timezone_id=project.TZ)
            listing = context.new_page()
            listing.goto(LISTING_URL, wait_until="domcontentloaded", timeout=timeout_ms)
            (run_dir / "listing.html").write_text(listing.content(), encoding="utf-8")
            listing.close()
            if not isins:
                isins.extend(isins_from_listing((run_dir / "listing.html").read_text(encoding="utf-8")))
            if not isins:
                raise RuntimeError("no share links found on the quotation list; see listing.html")
            print(f"found {len(isins)} shares on {LISTING_URL}")
            for i, isin in enumerate(isins, 1):
                page = context.new_page()
                page.set_default_timeout(timeout_ms)
                entry = {"isin": isin}
                try:
                    total_rows, visible_rows = uzse._capture_one(
                        page, {"isin": isin}, begin, end, uzse.BASE_URL, timeout_ms, log
                    )
                    html = page.content()
                    name = f"uzse_{isin}_{begin.replace('.', '')}_{end.replace('.', '')}.html"
                    (run_dir / name).write_text(html, encoding="utf-8")
                    parsed = uzse.parse_daily_page(html)
                    uzse.assert_page_ok(parsed, begin, end)
                    if parsed.isin != isin or visible_rows != len(parsed.rows):
                        raise RuntimeError(f"page {parsed.isin}, {visible_rows} visible vs {len(parsed.rows)} parsed rows")
                    entry.update(status="ok", path=name, sha256=project.file_sha256(run_dir / name),
                                 ticker=parsed.ticker, rows=len(parsed.rows), url=page.url,
                                 collected_at_tashkent=pd.Timestamp.now(tz=project.TZ).isoformat())
                except Exception as exc:  # noqa: BLE001 - recorded per share, the run continues
                    entry.update(status="skipped", reason=f"{type(exc).__name__}: {str(exc)[:300]}")
                finally:
                    page.close()
                captures.append(entry)
                print(f"  [{i}/{len(isins)}] {isin} {entry.get('ticker', '')}: {entry['status']} "
                      f"{entry.get('rows', entry.get('reason', ''))}")
                time.sleep(delay)  # human pace: one share page every few seconds
        finally:
            browser.close()
    return captures


def load_pages(run_dir: Path, captures: list[dict]) -> dict:
    """Re-read every saved page, check its SHA-256 against the manifest, parse it. Returns isin -> ParsedPage."""
    pages = {}
    for c in captures:
        if c.get("status") != "ok":
            continue
        path = run_dir / c["path"]
        if project.file_sha256(path) != c["sha256"]:
            raise RuntimeError(f"evidence was modified after capture: {path.name}")
        pages[c["isin"]] = uzse.parse_daily_page(path.read_text(encoding="utf-8"))
    return pages


# --------------------------------------------------------------------------- 3-5. analysis of one share
def price_statistics(rows: pd.DataFrame) -> dict:
    """Daily returns R = 100 * change / previous close (in %) and the tests used by the signal rule."""
    ret = (100 * rows["change"] / (rows["close"] - rows["change"])).to_numpy(dtype=float)
    n = len(ret)
    mean, sd = float(ret.mean()), float(ret.std(ddof=1)) if n > 1 else float("nan")
    out = {"n_returns": n, "mean_ret_pct": mean, "sd_ret_pct": sd}
    # t-test H0: mu = 0 and 95 % confidence interval (Hogg 7.1, 8.1)
    if n > 2 and sd > 0:
        t = mean / (sd / math.sqrt(n))
        out["t_p"] = float(2 * stats.t.sf(abs(t), n - 1))
        half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
        out["ci95_low"], out["ci95_high"] = mean - half, mean + half
    else:
        out["t_p"], out["ci95_low"], out["ci95_high"] = float("nan"), float("nan"), float("nan")
    # Wilcoxon signed-rank test H0: median = 0, zero days dropped (Hogg 8.4)
    nonzero = ret[ret != 0]
    out["wilcoxon_p"] = float(stats.wilcoxon(nonzero, method="approx").pvalue) if len(nonzero) >= 10 else float("nan")
    # Bayesian probability that a trading day is more likely up than down: Beta(1,1) prior (Hogg 6.8)
    up, down = int((ret > 0).sum()), int((ret < 0).sum())
    out["up_days"], out["down_days"], out["flat_days"] = up, down, int((ret == 0).sum())
    out["p_up_freq"] = up / (up + down) if up + down else float("nan")
    out["bayes_P_up_more_likely"] = float(stats.beta(up + 1, down + 1).sf(0.5))
    out["period_change_pct"] = float(100 * (rows["close"].iloc[-1] / (rows["close"].iloc[0] - rows["change"].iloc[0]) - 1))
    return out


def signal(st: dict, n_days: int, alpha_adj: float) -> tuple[str, str]:
    """The fixed rule from the module docstring. Returns (signal, explanation)."""
    if n_days < MIN_DAYS:
        return "LOW DATA", f"{n_days} trading days < {MIN_DAYS}"
    tp, wp, mean = st["t_p"], st["wilcoxon_p"], st["mean_ret_pct"]
    if not (np.isfinite(tp) and np.isfinite(wp)):
        return "HOLD", "tests not computable (price almost never changed)"
    if tp < alpha_adj and wp < alpha_adj:
        return ("BUY*" if mean > 0 else "SELL*"), f"t p={tp:.2g}, Wilcoxon p={wp:.2g} < {alpha_adj:.2g}"
    weak = " (weak trend: p < 0.05 without the correction)" if min(tp, wp) < ALPHA else ""
    return "HOLD", f"no evidence: t p={tp:.2f}, Wilcoxon p={wp:.2f}{weak}"


def volume_forecast(page, capture: dict, run_dir: Path, origin: pd.Timestamp) -> dict:
    """curve_fit vs last-value baseline on the last TEST_DAYS trading days, then a 4-day forecast on all days."""
    panel = uzse.page_to_panel_rows(page, source_url=capture.get("url", ""), raw_path=str(run_dir / capture["path"]),
                                    sha256=capture["sha256"], collected_at=capture.get("collected_at_tashkent", ""))
    panel = project.validate_panel(panel, min_intervals=MIN_DAYS)
    out = {}
    try:
        _, _, _, _, metrics, _ = analysis.evaluate_holdout(panel, TEST_DAYS)
        m = next(iter(metrics.values()))
        out.update(model_mae=m["curve_replay"]["mae"], baseline_mae=m["last_value_baseline"]["mae"],
                   model_beats_baseline=bool(m["curve_replay"]["mae"] < m["last_value_baseline"]["mae"]))
        scen, params = analysis.build_scenarios(panel, {page.isin: float(page.rows["close"].iloc[-1])}, origin)
        base = scen[scen["prediction_kind"] == "future_base"]
        out.update(forecast_units_per_day=float(base["predicted_units"].iloc[0]),
                   forecast_range_low=float(base["range_low"].iloc[0]), forecast_range_high=float(base["range_high"].iloc[0]),
                   forecast_days=", ".join(d.strftime("%d.%m") for d in base["interval_start"]),
                   b_final_refit=float(params["b"].iloc[0]) if "b" in params else float("nan"), forecast_rows=scen)
    except Exception as exc:  # noqa: BLE001 - e.g. a constant price makes the curve unidentifiable
        out["model_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        out["forecast_units_per_day"] = float(page.rows["units"].iloc[-1])  # fall back to the baseline, labelled
        out["forecast_note"] = "baseline only (last value), curve not identifiable"
    return out


def analyse(pages: dict, captures: dict, run_dir: Path, top: int, end: str):
    ranked = sorted(pages.values(), key=lambda p: float(p.rows["turnover_uzs"].sum()), reverse=True)[:top]
    alpha_adj = ALPHA / max(len(ranked), 1)
    origin = uzse._stamp(uzse.parse_date(end)) + pd.Timedelta(days=1)  # end of the last requested day
    summary, forecasts = [], []
    for rank, page in enumerate(ranked, 1):
        rows = page.rows
        st = price_statistics(rows)
        sig, why = signal(st, len(rows), alpha_adj)
        row = {"rank": rank, "ticker": page.ticker, "isin": page.isin, "issuer": page.issuer,
               "trading_days": len(rows), "turnover_uzs": float(rows["turnover_uzs"].sum()),
               "last_close": float(rows["close"].iloc[-1]), **st, "signal": sig, "signal_reason": why,
               "alpha_bonferroni": alpha_adj}
        if len(rows) >= MIN_DAYS + TEST_DAYS:
            vol = volume_forecast(page, captures[page.isin], run_dir, origin)
            frame = vol.pop("forecast_rows", None)
            if frame is not None:
                forecasts.append(frame.assign(ticker=page.ticker))
            row.update(vol)
        else:
            row["forecast_note"] = f"not enough days for a holdout ({len(rows)} < {MIN_DAYS + TEST_DAYS})"
        summary.append(row)
    return pd.DataFrame(summary), (pd.concat(forecasts, ignore_index=True) if forecasts else pd.DataFrame()), alpha_adj


def print_table(summary: pd.DataFrame, alpha_adj: float, begin: str, end: str):
    print(f"\nTOP {len(summary)} SHARES BY TURNOVER, {begin} - {end}  (Bonferroni alpha = 0.05/{len(summary)} = {alpha_adj:.4f})")
    print(f"{'#':>2} {'ticker':<7} {'days':>4} {'turnover, bn UZS':>16} {'close':>10} {'period %':>9} "
          f"{'P(up)':>6} {'vol. forecast/day':>17} {'model<base':>10}  signal")
    for _, r in summary.iterrows():
        fc = r.get("forecast_units_per_day", float("nan"))
        beats = r.get("model_beats_baseline")
        print(f"{r['rank']:>2} {r['ticker']:<7} {r['trading_days']:>4} {r['turnover_uzs'] / 1e9:>16,.2f} "
              f"{r['last_close']:>10,.2f} {r['period_change_pct']:>+9.1f} {r['p_up_freq']:>6.0%} "
              f"{fc:>17,.0f} {('yes' if beats else 'no') if isinstance(beats, (bool, np.bool_)) else '-':>10}  {r['signal']}")
    counts = summary["signal"].value_counts().to_dict()
    print(f"\nsignals: {counts}")
    print("* BUY*/SELL* = a statistically significant trend in the PAST window after the Bonferroni correction;")
    print("  HOLD = no such evidence. A description of past data, not investment advice.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--months", type=int, default=3)
    ap.add_argument("--begin")
    ap.add_argument("--end")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between share pages (be polite to the site)")
    ap.add_argument("--timeout-ms", type=int, default=20000)
    ap.add_argument("--output", default=str(ROOT / "outputs_top40"))
    ap.add_argument("--replay-manifest")
    args = ap.parse_args()
    if bool(args.begin) != bool(args.end):
        ap.error("--begin and --end must be given together")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    if args.replay_manifest:
        manifest_path = Path(args.replay_manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        run_dir = manifest_path.parent
        begin, end = manifest["requested_window"]["begin"], manifest["requested_window"]["end"]
    else:
        window = uzse.Window.fixed(args.begin, args.end) if args.begin else uzse.Window.rolling(args.months)
        begin, end = window.resolve(pd.Timestamp.now(tz=project.TZ))
        run_dir = project._new_run_dir(out)
        manifest = {"status": "running", "listing_url": LISTING_URL, "requested_window": {"begin": begin, "end": end},
                    "attribution": uzse.ATTRIBUTION, "started_at_tashkent": pd.Timestamp.now(tz=project.TZ).isoformat(),
                    "captures": [], "log": []}
        try:
            manifest["captures"] = collect_all(run_dir, [], begin, end, timeout_ms=args.timeout_ms,
                                               delay=args.delay, log=manifest["log"])
            manifest["status"] = "complete"
        except Exception as exc:
            manifest.update(status="failed", error_message=str(exc))
            raise
        finally:
            project._write_manifest(run_dir, manifest)

    print(f"window: {begin} - {end}; run folder: {run_dir}")
    pages = load_pages(run_dir, manifest["captures"])
    skipped = [c for c in manifest["captures"] if c.get("status") != "ok"]
    print(f"shares with data: {len(pages)}; skipped: {len(skipped)} (reasons in manifest.json)")
    captures = {c["isin"]: c for c in manifest["captures"] if c.get("status") == "ok"}
    summary, forecasts, alpha_adj = analyse(pages, captures, run_dir, args.top, end)
    summary.to_csv(out / "top40_summary.csv", index=False, encoding="utf-8")
    if not forecasts.empty:
        forecasts.to_csv(out / "top40_forecasts.csv", index=False, encoding="utf-8")
    print_table(summary, alpha_adj, begin, end)
    print(f"\nfiles: {out / 'top40_summary.csv'}, {out / 'top40_forecasts.csv'}")


if __name__ == "__main__":
    main()
