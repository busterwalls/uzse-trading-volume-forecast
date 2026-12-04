"""Offline tests for scripts/top40_forecast.py (no browser, no network)."""

import hashlib
import importlib.util
import json
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "pilot"
spec = importlib.util.spec_from_file_location("top40_forecast", ROOT / "scripts" / "top40_forecast.py")
top40 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(top40)


def fake_rows(returns_pct, start_close=100.0):
    closes, changes, close = [], [], start_close
    for r in returns_pct:
        new = close * (1 + r / 100)
        changes.append(new - close)
        closes.append(new)
        close = new
    return pd.DataFrame({"close": closes, "change": changes})


class DiscoveryTests(unittest.TestCase):
    def test_only_share_links_once_each_in_page_order(self):
        html = ('<a href="/isu_infos/STK?isu_cd=UZ7043200003">URTS</a>'
                '<a href="/isu_infos/BND?isu_cd=UZ6043200003">bond</a>'
                '<a href="/isu_infos/STK?begin_date=27.08.2026&amp;isu_cd=UZ7001560000">AGBA</a>'
                '<a href="/isu_infos/STK?isu_cd=UZ7043200003">again</a>')
        self.assertEqual(top40.isins_from_listing(html), ["UZ7043200003", "UZ7001560000"])


class SignalRuleTests(unittest.TestCase):
    def test_strong_steady_rise_is_buy_and_fall_is_sell(self):
        rng = np.random.default_rng(0)
        up = top40.price_statistics(fake_rows(1.0 + rng.normal(0, 0.2, 60)))
        down = top40.price_statistics(fake_rows(-1.0 + rng.normal(0, 0.2, 60)))
        self.assertEqual(top40.signal(up, 60, 0.05 / 40)[0], "BUY*")
        self.assertEqual(top40.signal(down, 60, 0.05 / 40)[0], "SELL*")

    def test_noise_is_hold_and_short_history_is_low_data(self):
        rng = np.random.default_rng(1)
        noise = top40.price_statistics(fake_rows(rng.normal(0, 2, 60)))
        self.assertEqual(top40.signal(noise, 60, 0.05 / 40)[0], "HOLD")
        self.assertEqual(top40.signal(noise, 10, 0.05 / 40)[0], "LOW DATA")


class ReplayTests(unittest.TestCase):
    def make_run(self, tmp):
        run = Path(tmp) / "run"
        run.mkdir()
        captures = []
        for name, isin in (("urts_manual_save_2026-11-21.html", "UZ7043200003"), ("agba_manual_save_2026-11-21.html", "UZ7001560000")):
            shutil.copy(PILOT / name, run / name)
            captures.append({"isin": isin, "status": "ok", "path": name, "url": "pilot",
                             "sha256": hashlib.sha256((run / name).read_bytes()).hexdigest(),
                             "collected_at_tashkent": "2026-11-21T19:00:00+05:00"})
        captures.append({"isin": "UZ7000000000", "status": "skipped", "reason": "no rows"})
        (run / "manifest.json").write_text(json.dumps({"requested_window": {"begin": "24.08.2026", "end": "20.11.2026"},
                                                       "captures": captures}), encoding="utf-8")
        return run, captures

    def test_ranked_summary_and_forecasts_from_saved_pages(self):
        with TemporaryDirectory() as tmp:
            run, captures = self.make_run(tmp)
            pages = top40.load_pages(run, captures)
            ok = {c["isin"]: c for c in captures if c["status"] == "ok"}
            summary, forecasts, alpha = top40.analyse(pages, ok, run, 40, "20.11.2026")
            self.assertEqual(list(summary["ticker"]), ["URTS", "AGBA"])  # URTS has the larger turnover
            self.assertAlmostEqual(alpha, 0.025)
            self.assertTrue(set(summary["signal"]) <= {"BUY*", "SELL*", "HOLD", "LOW DATA"})
            self.assertEqual(len(forecasts), 2 * 4 * 2)  # 2 shares x 4 days x 2 scenarios
            self.assertTrue((forecasts["predicted_units"] > 0).all())

    def test_edited_evidence_is_refused(self):
        with TemporaryDirectory() as tmp:
            run, captures = self.make_run(tmp)
            path = run / captures[0]["path"]
            path.write_text(path.read_text(encoding="utf-8") + "changed", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                top40.load_pages(run, captures)


if __name__ == "__main__":
    unittest.main()
