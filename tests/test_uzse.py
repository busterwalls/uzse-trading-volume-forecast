"""Tests for the UZSE adapter and the modelling steps.

They use the two pages saved by hand on 2026-11-21 (data/pilot/) as offline fixtures. The browser test
serves those pages from a local stand-in server, so it needs Playwright's Chromium but no internet.
"""

import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from src import analysis, project, uzse  # noqa: E402

PILOT = ROOT / "data" / "pilot"
# The saved pages cover exactly this window. Browser tests pass it explicitly so they do not depend on today's date.
PILOT_WINDOW = uzse.Window.fixed("24.08.2026", "20.11.2026")
URTS_HTML = (PILOT / "urts_manual_save_2026-11-21.html").read_text(encoding="utf-8")
AGBA_HTML = (PILOT / "agba_manual_save_2026-11-21.html").read_text(encoding="utf-8")


def pilot_panel():
    frames = []
    for html in (URTS_HTML, AGBA_HTML):
        page = uzse.parse_daily_page(html)
        frames.append(
            uzse.page_to_panel_rows(
                page,
                source_url="http://example.test/page",
                raw_path="run/page.html",
                sha256="a" * 64,
                collected_at="2026-11-21T19:00:00+05:00",
            )
        )
    return pd.concat(frames, ignore_index=True)


class ParserTests(unittest.TestCase):
    def test_number_and_date_parsing(self):
        self.assertEqual(uzse.parse_number("\n  12,899 "), 12899.0)
        self.assertEqual(uzse.parse_number("295,045,896.36"), 295045896.36)
        self.assertEqual(str(uzse.parse_date("24.08.2026")), "2026-08-24")
        with self.assertRaises(ValueError):
            uzse.parse_number("1O0")
        with self.assertRaises(ValueError):
            uzse.parse_date("2026-08-24")

    def test_change_sign_comes_from_css_class(self):
        self.assertEqual(uzse.parse_signed_change(" ▲ 100 ", "price-up"), 100.0)
        self.assertEqual(uzse.parse_signed_change(" ▼ 2,294 ", "price-down"), -2294.0)
        self.assertEqual(uzse.parse_signed_change(" 0 ", ""), 0.0)
        with self.assertRaises(ValueError):
            uzse.parse_signed_change(" 5 ", "")

    def test_saved_pages_reconcile_with_their_own_summary(self):
        for html, ticker, rows in ((URTS_HTML, "URTS", 62), (AGBA_HTML, "AGBA", 59)):
            page = uzse.parse_daily_page(html)
            self.assertEqual((page.ticker, len(page.rows), page.total_days), (ticker, rows, rows))
            self.assertTrue(all(c["ok"] for c in uzse.page_checks(page)), uzse.page_checks(page))

    def test_flat_price_days_are_kept(self):
        page = uzse.parse_daily_page(AGBA_HTML)
        self.assertEqual(int((page.rows["change"] == 0).sum()), 8)

    def test_hidden_rows_are_still_parsed(self):
        # only the first 20 rows are visible on the saved page; all 62 are in the HTML
        self.assertEqual(len(uzse.parse_daily_page(URTS_HTML).rows), 62)

    def test_page_without_daily_table_is_rejected(self):
        with self.assertRaises(ValueError):
            uzse.parse_daily_page("<html><body><table><tr><td>x</td></tr></table></body></html>")

    def test_window_mismatch_is_rejected(self):
        page = uzse.parse_daily_page(URTS_HTML)
        with self.assertRaises(RuntimeError):
            uzse.assert_page_ok(page, "01.01.2026", "02.01.2026")

    def test_summary_found_without_the_old_section_id(self):
        # On 28.11.2026 uzse.uz dropped id="uzse-tr-days" from the daily block. The summary must still be
        # read, and it must be the block right before the daily table, not an earlier decoy block.
        new_layout = URTS_HTML.replace('id="uzse-tr-days"', "")
        decoy = '<ul class="uzse-tr__kpi"><li>Цена закрытия, мин – макс<b>1 – 2</b></li></ul>'
        new_layout = new_layout.replace("<body", decoy + "<body", 1) if "<body" in new_layout else decoy + new_layout
        self.assertNotIn('id="uzse-tr-days"', new_layout)
        page = uzse.parse_daily_page(new_layout)
        self.assertEqual(page.total_days, 62)
        self.assertTrue(all(c["ok"] for c in uzse.page_checks(page)))


class PanelTests(unittest.TestCase):
    def test_price_start_is_previous_close_not_same_day_close(self):
        page = uzse.parse_daily_page(URTS_HTML)
        panel = uzse.page_to_panel_rows(page, source_url="u", raw_path="r", sha256="b" * 64, collected_at="2026-11-21T19:00:00+05:00")
        rows = page.rows
        self.assertEqual(panel["price_start"].iloc[0], 11229.0)  # 11,150 close minus the recorded change -79
        self.assertTrue(np.allclose(panel["price_start"].iloc[1:].to_numpy(), rows["close"].iloc[:-1].to_numpy()))

    def test_panel_passes_project_validation(self):
        checked = project.validate_panel(pilot_panel())
        self.assertEqual(str(checked["interval_start"].dtype), project.TS_DTYPE)
        self.assertTrue(checked["rating_start"].isna().all() and checked["review_count_start"].isna().all())
        self.assertEqual(set(checked["currency"]), {"UZS"})

    def test_alignment_keeps_only_common_days_and_logs_the_rest(self):
        aligned, excluded = uzse.align_common_days(pilot_panel())
        counts = aligned.groupby("interval_start").product_id.nunique()
        self.assertTrue((counts == 2).all())
        self.assertEqual(len(excluded), 3)  # URTS 24-26.08 are before AGBA's saved window
        self.assertTrue(excluded["reason"].str.contains("missing").all())

    def test_calendar_audit_explains_closed_days(self):
        raw = {}
        for html in (URTS_HTML, AGBA_HTML):
            page = uzse.parse_daily_page(html)
            raw[page.ticker] = set(page.rows["trade_date"])
        audit = uzse.calendar_audit(raw, "27.08.2026", "20.11.2026").set_index("date")
        self.assertEqual(audit.loc["2026-08-31", "status"], "official_holiday_closed")
        self.assertEqual(audit.loc["2026-09-01", "status"], "official_holiday_closed")
        self.assertEqual(audit.loc["2026-10-01", "status"], "official_holiday_closed")
        self.assertEqual(audit.loc["2026-08-29", "status"], "weekend_closed")
        self.assertNotIn("unexplained_weekday_gap", set(audit["status"]))


class ModelTests(unittest.TestCase):
    def setUp(self):
        aligned, _ = uzse.align_common_days(pilot_panel())
        self.data = project.validate_panel(aligned)

    def test_two_parameter_fit_and_metrics_agree_with_numpy(self):
        train, test, fits, predictions, metrics, parameters = analysis.evaluate_holdout(self.data)
        for pid, entry in metrics.items():
            self.assertEqual(entry["curve_replay"]["n"], 4)
            for key in ("curve_replay", "curve_exante", "last_value_baseline"):
                self.assertAlmostEqual(entry[key]["mae"], entry[key]["numpy_check"]["mae"], places=9)
                self.assertAlmostEqual(entry[key]["rmse"], entry[key]["numpy_check"]["rmse"], places=9)
            self.assertEqual(len(fits[pid]["parameters"]), 2)
        self.assertEqual(set(predictions["prediction_kind"]), {"training_fit", "conditional_holdout_replay", "exante_frozen_price"})

    def test_baseline_uses_training_data_only(self):
        train, test, _, predictions, metrics, _ = analysis.evaluate_holdout(self.data)
        for pid, entry in metrics.items():
            last_training = float(train[train.product_id == pid].sort_values("interval_start").sales_units.iloc[-1])
            self.assertEqual(entry["baseline_value_units"], last_training)
        self.assertLess(train["interval_end"].max(), test["interval_start"].min() + pd.Timedelta(seconds=1))

    def test_future_days_skip_weekends_and_holidays(self):
        from datetime import date

        self.assertEqual([d.isoformat() for d in analysis.next_trading_days(date(2026, 11, 20), 4)], ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"])
        self.assertEqual(analysis.next_trading_days(date(2026, 8, 28), 1)[0].isoformat(), "2026-09-02")  # 31.08 and 01.09 closed

    def test_changed_price_scenario_uses_the_stated_multiplier(self):
        closes = {pid: 1000.0 for pid in self.data.product_id.unique()}
        scenarios, _ = analysis.build_scenarios(self.data, closes, pd.Timestamp("2026-11-21T19:00:00+05:00"))
        base = scenarios[scenarios.prediction_kind == "future_base"]
        changed = scenarios[scenarios.prediction_kind == "future_changed_price"]
        self.assertTrue(np.allclose(base.price_start, 1000.0))
        self.assertTrue(np.allclose(changed.price_start, 1000.0 * (1 + analysis.PRICE_CHANGE)))
        self.assertEqual(len(base), 8)  # four days x two products
        self.assertTrue((scenarios.range_low <= scenarios.predicted_units).all() and (scenarios.predicted_units <= scenarios.range_high).all())

    def test_scenario_intervals_start_at_or_after_the_origin(self):
        origin = self.data["interval_end"].max()  # the data cutoff used by scripts/run_uzse.py
        closes = {pid: 1000.0 for pid in self.data.product_id.unique()}
        scenarios, _ = analysis.build_scenarios(self.data, closes, origin)
        self.assertTrue((scenarios["interval_start"] >= origin).all())
        self.assertTrue((scenarios["origin_timestamp"] == origin.isoformat()).all())

    def test_figures_work_with_holdout_only_predictions(self):
        """scripts/run_project.py passes only holdout rows (no kind column, no training fit, no scenarios)."""
        train, test, _, predictions, _, _ = analysis.evaluate_holdout(self.data)
        holdout = predictions[predictions.prediction_kind == "conditional_holdout_replay"].drop(columns=["prediction_kind"])
        with TemporaryDirectory() as tmp:
            self.assertEqual(len(project.make_figures(self.data, holdout, tmp)), 6)

    def test_figures_are_written(self):
        train, test, _, predictions, _, _ = analysis.evaluate_holdout(self.data)
        closes = {pid: 1000.0 for pid in self.data.product_id.unique()}
        scenarios, _ = analysis.build_scenarios(self.data, closes, pd.Timestamp("2026-11-21T19:00:00+05:00"))
        with TemporaryDirectory() as tmp:
            paths = project.make_figures(self.data, pd.concat([predictions, scenarios], ignore_index=True), tmp)
            self.assertEqual(
                sorted(Path(p).name for p in paths),
                sorted(["sales.png", "prices.png", "reviews.png", "price_sales.png", "correlations.png", "forecast_residuals.png"]),
            )
            self.assertTrue(all(Path(p).stat().st_size > 5000 for p in paths))
            matrix = pd.read_csv(Path(tmp) / f"correlation_spearman_{self.data.product_id.iloc[0]}.csv", index_col=0)
            self.assertTrue(np.isnan(matrix.loc["rating_start", "sales_units"]))  # missing is NaN, not 0


class WindowTests(unittest.TestCase):
    @staticmethod
    def tashkent(text):
        return pd.Timestamp(text, tz="Asia/Tashkent")

    def test_rolling_window_is_the_last_three_months_up_to_yesterday(self):
        window = uzse.Window.rolling(3)
        self.assertEqual(window.resolve(self.tashkent("2026-11-24 14:30")), ("23.08.2026", "23.11.2026"))

    def test_months_parameter_changes_the_length(self):
        moment = self.tashkent("2026-11-24 14:30")
        self.assertEqual(uzse.Window.rolling(1).resolve(moment), ("23.10.2026", "23.11.2026"))
        self.assertEqual(uzse.Window.rolling(6).resolve(moment), ("23.05.2026", "23.11.2026"))

    def test_the_clock_is_read_in_tashkent_time(self):
        window = uzse.Window.rolling(3)
        # 23:30 UTC on 24.11 is already 04:30 on 25.11 in Tashkent, so yesterday is 24.11
        self.assertEqual(window.resolve(pd.Timestamp("2026-11-24 23:30", tz="UTC")), ("24.08.2026", "24.11.2026"))
        # one second after local midnight the previous day counts as complete
        self.assertEqual(window.resolve(self.tashkent("2026-11-25 00:00:01")), ("24.08.2026", "24.11.2026"))
        # one second before it, it does not
        self.assertEqual(window.resolve(self.tashkent("2026-11-24 23:59:59")), ("23.08.2026", "23.11.2026"))

    def test_month_arithmetic_clips_to_the_shorter_month(self):
        self.assertEqual(
            uzse.Window.rolling(3).resolve(self.tashkent("2026-05-31 09:00")), ("28.02.2026", "30.05.2026")
        )

    def test_resolve_needs_a_timezone_aware_moment(self):
        with self.assertRaises(ValueError):
            uzse.Window.rolling(3).resolve(pd.Timestamp("2026-11-24 14:30"))

    def test_fixed_window_ignores_the_clock(self):
        window = uzse.Window.fixed("24.08.2026", "20.11.2026")
        self.assertEqual(window.resolve(self.tashkent("2030-01-01 10:00")), ("24.08.2026", "20.11.2026"))
        self.assertEqual(window.resolve(), ("24.08.2026", "20.11.2026"))

    def test_invalid_windows_are_rejected(self):
        for months in (0, 13, -1, True, 3.0, "3", None):
            with self.subTest(months=months), self.assertRaises(ValueError):
                uzse.Window.rolling(months)
        bad_pairs = [
            ("20.11.2026", "24.08.2026"),  # begin after end
            ("2026-08-24", "2026-11-20"),  # wrong date format
            ("24.08.2026", ""),
            ("", "20.11.2026"),
            ("31.02.2026", "20.11.2026"),  # no such day
        ]
        for begin, end in bad_pairs:
            with self.subTest(begin=begin, end=end), self.assertRaises(ValueError):
                uzse.Window.fixed(begin, end)
        with self.assertRaises(ValueError):
            uzse.Window(mode="weekly")

    def test_from_config_reads_both_modes_and_rejects_typos(self):
        self.assertEqual(uzse.Window.from_config({"mode": "rolling", "months": 2}), uzse.Window.rolling(2))
        self.assertEqual(uzse.Window.from_config({}), uzse.Window.rolling(3))
        fixed = {"mode": "fixed", "fixed_begin": "24.08.2026", "fixed_end": "20.11.2026"}
        self.assertEqual(uzse.Window.from_config(fixed), PILOT_WINDOW)
        with self.assertRaises(ValueError):
            uzse.Window.from_config({"mode": "rollng", "months": 3})


MISSING = object()


class ConfigTests(unittest.TestCase):
    @staticmethod
    def changed_config(directory, **changes):
        config = json.loads((ROOT / "config" / "project.json").read_text(encoding="utf-8"))
        for key, value in changes.items():
            if value is MISSING:
                del config[key]
            else:
                config[key] = value
        path = Path(directory) / "project.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return path

    def test_shipped_config_keeps_the_course_template_keys(self):
        config = uzse.load_config()
        for key in ("source_url", "source_kind", "timezone", "interval", "min_intervals_per_product",
                    "test_intervals", "future_intervals", "independent_source_required_unless_instructor_assigns_fixture"):
            self.assertIn(key, config)
        self.assertEqual(config["timezone"], project.TZ)
        self.assertEqual(config["min_intervals_per_product"], 20)
        self.assertIs(config["independent_source_required_unless_instructor_assigns_fixture"], True)
        self.assertIs(config["teaching_fixture_used_as_assessed_source"], False)
        self.assertNotEqual(config["source_kind"], "teaching_fixture")

    def test_config_values_reach_the_code(self):
        config = uzse.CONFIG
        self.assertEqual({t: p["isin"] for t, p in uzse.PRODUCTS.items()}, config["securities"])
        self.assertEqual(analysis.FUTURE_INTERVALS, config["future_intervals"])
        self.assertEqual(analysis.PRICE_CHANGE, config["changed_price_scenario"])
        self.assertEqual({str(d) for d in uzse.OFFICIAL_HOLIDAYS}, set(config["holidays"]))
        self.assertEqual(uzse.default_window(), uzse.Window.from_config(config["window"]))

    def test_broken_configs_fail_with_a_clear_error(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(uzse.load_config(self.changed_config(tmp))["timezone"], project.TZ)
            with self.assertRaises(FileNotFoundError):
                uzse.load_config(Path(tmp) / "nope.json")
            broken = {
                "missing key": {"window": MISSING},
                "wrong timezone": {"timezone": "UTC"},
                "securities as a list": {"securities": ["UZ7043200003"]},
                "empty securities": {"securities": {}},
                "zero test intervals": {"test_intervals": 0},
                "boolean future intervals": {"future_intervals": True},
                "price change of -100 %": {"changed_price_scenario": -1},
                "malformed holiday date": {"holidays": {"31.08.2026": "wrong format"}},
                "malformed verified-through date": {"holidays_verified_through": "end of November"},
            }
            for name, changes in broken.items():
                with self.subTest(name), self.assertRaises(ValueError):
                    uzse.load_config(self.changed_config(tmp, **changes))

    def test_holiday_guard_warns_only_beyond_the_verified_range(self):
        verified = pd.Timestamp(uzse.CONFIG["holidays_verified_through"]).date()
        self.assertIsNone(uzse.holiday_coverage_note(verified))
        note = uzse.holiday_coverage_note(verified + pd.Timedelta(days=3))
        self.assertIn(verified.isoformat(), note)
        self.assertIn("extend", note)


class RunScriptTests(unittest.TestCase):
    @staticmethod
    def load_script():
        spec = importlib.util.spec_from_file_location("run_uzse_script", ROOT / "scripts" / "run_uzse.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_an_older_database_is_never_merged_into_a_new_run(self):
        script = self.load_script()
        with TemporaryDirectory() as tmp:
            stale = Path(tmp) / "project.sqlite"
            stale.write_bytes(b"rows of an earlier window")
            self.assertEqual(script.fresh_database_path(tmp), stale)
            self.assertFalse(stale.exists())
            self.assertEqual(script.fresh_database_path(tmp), stale)  # nothing to remove is fine


class CommandLineTests(unittest.TestCase):
    """Argument checks run before any browser, network or output file is touched."""

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_uzse.py"), "--output", "unused_test_output", *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT, timeout=120,
            env={**os.environ, "PYTHONUTF8": "1"},
        )

    def test_inconsistent_window_options_are_refused(self):
        cases = {
            ("--begin", "24.08.2026"): "--begin and --end must be given together",
            ("--begin", "24.08.2026", "--end", "20.11.2026", "--months", "2"): "either --months",
            ("--replay-manifest", "x.json", "--months", "2"): "replay uses the window stored in the manifest",
            ("--months", "0"): "months must be an integer",
            ("--begin", "20.11.2026", "--end", "24.08.2026"): "begin <= end",
        }
        for args, message in cases.items():
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)
        self.assertFalse((ROOT / "unused_test_output").exists())


@unittest.skipUnless(importlib.util.find_spec("playwright"), "Install requirements.txt: Playwright is required")
class BrowserCollectionTests(unittest.TestCase):
    """Real Chromium, local stand-in for uzse.uz (the saved pages)."""

    def test_collect_replay_and_tamper_detection(self):
        import uzse_mock

        server, url = uzse_mock.start_server()
        try:
            with TemporaryDirectory() as tmp:
                panel, raw, checks, run_dir = uzse.collect_uzse(
                    tmp, window=PILOT_WINDOW, base_url=url, block_external=True, timeout_ms=20000
                )
                self.assertEqual(panel.groupby("product_id").size().to_dict(), {"UZ7001560000": 59, "UZ7043200003": 62})
                self.assertTrue(checks["ok"].all())
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["status"], "complete")
                self.assertEqual(manifest["requested_window"]["mode"], "fixed")
                self.assertTrue(all(c["visible_rows"] == c["rows"] for c in manifest["captures"]))
                again, _, _ = uzse.replay_uzse(run_dir / "manifest.json")
                self.assertTrue(again.equals(panel))
                capture = run_dir / manifest["captures"][0]["path"]
                capture.write_text(capture.read_text(encoding="utf-8") + "<!-- edited -->", encoding="utf-8")
                with self.assertRaises(ValueError):
                    uzse.replay_uzse(run_dir / "manifest.json")
        finally:
            server.shutdown()

    def test_rolling_window_is_computed_from_the_clock_typed_into_the_form_and_recorded(self):
        import uzse_mock

        now = pd.Timestamp("2026-11-21 10:00", tz="Asia/Tashkent")  # Saturday: the last completed day is Friday 20.11
        server, url = uzse_mock.start_server()
        try:
            with TemporaryDirectory() as tmp:
                panel, _, checks, run_dir = uzse.collect_uzse(
                    tmp, window=uzse.Window.rolling(3), now=now, base_url=url, block_external=True, timeout_ms=20000
                )
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    manifest["requested_window"],
                    {
                        "begin": "20.08.2026",
                        "end": "20.11.2026",
                        "mode": "rolling",
                        "months": 3,
                        "resolved_at_tashkent": now.isoformat(),
                    },
                )
                self.assertEqual(len(panel), 121)
                self.assertTrue(checks["ok"].all())
                # the saved page echoes the dates the collector typed (the stand-in server shows the submitted dates)
                saved = uzse.parse_daily_page((run_dir / manifest["captures"][0]["path"]).read_text(encoding="utf-8"))
                self.assertEqual((saved.begin_input, saved.end_input), ("20.08.2026", "20.11.2026"))
                self.assertIn("20082026_20112026", manifest["captures"][0]["path"])
                # replay uses the window stored in the manifest, not the clock
                again, _, _ = uzse.replay_uzse(run_dir / "manifest.json")
                self.assertTrue(again.equals(panel))
        finally:
            server.shutdown()

    def test_blocked_button_falls_back_to_submitting_the_form(self):
        import uzse_mock

        uzse_mock.COVER_BUTTON = True
        server, url = uzse_mock.start_server()
        try:
            with TemporaryDirectory() as tmp:
                panel, _, checks, run_dir = uzse.collect_uzse(
                    tmp, window=PILOT_WINDOW, base_url=url, block_external=True, timeout_ms=4000, retries=0
                )
                self.assertEqual(len(panel), 121)
                events = [e["event"] for e in json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["log"]]
                self.assertIn("click_timed_out_form_submitted_directly", events)
        finally:
            uzse_mock.COVER_BUTTON = False
            server.shutdown()

    def test_unreachable_site_writes_failed_manifest_and_raises(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(Exception):
                uzse.collect_uzse(tmp, window=PILOT_WINDOW, base_url="http://127.0.0.1:9/isu_infos/STK", timeout_ms=1500, retries=0)
            manifests = list(Path(tmp).glob("*/manifest.json"))
            self.assertEqual(len(manifests), 1)
            failed = json.loads(manifests[0].read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["captures"], [])
            self.assertTrue(failed["error_message"])


@unittest.skipUnless(importlib.util.find_spec("sqlalchemy"), "Install requirements.txt: SQLAlchemy is required")
class DatabaseOnRealShapeTests(unittest.TestCase):
    def test_uzse_panel_round_trip_and_reconciliation(self):
        aligned, _ = uzse.align_common_days(pilot_panel())
        panel = project.validate_panel(aligned)
        engine = project.create_store(":memory:")
        try:
            self.assertEqual(project.store_panel(engine, panel), {"inserted": len(panel), "existing": 0})
            self.assertEqual(project.store_panel(engine, panel), {"inserted": 0, "existing": len(panel)})
            back = project.extract_panel(engine)
            self.assertEqual(len(back), len(panel))
            totals = project.store_aggregates(engine).set_index("product_id")["total_units"]
            expected = panel.groupby("product_id")["sales_units"].sum()
            self.assertTrue((totals == expected).all())
        finally:
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
