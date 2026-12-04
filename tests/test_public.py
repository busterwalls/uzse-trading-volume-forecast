"""Visible contract tests. Additional data and evidence are assessed by the instructor."""

import hashlib
import html
import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from src import project as solution


def sample_panel(n=20):
    rows = []
    for pid in ("alpha", "beta"):
        for i in range(n):
            start = pd.Timestamp("2025-01-01", tz="Asia/Tashkent") + pd.Timedelta(days=i)
            rows.append(
                {
                    "product_id": pid,
                    "product_name": pid + " standard",
                    "seller_id": "seller",
                    "variant": "one",
                    "currency": "UNSPECIFIED",
                    "interval_start": start,
                    "interval_end": start + pd.Timedelta(days=1),
                    "price_start": 90 + (i * 7) % 20,
                    "rating_start": 4 + (i % 5) * 0.1,
                    "review_count_start": 100 + i,
                    "sales_units": 20 + (i % 9),
                    "is_weekend": int(start.weekday() >= 5),
                    "is_holiday": 0,
                    "source_url": "http://127.0.0.1/teaching",
                    "source_kind": "teaching_fixture",
                    "raw_path": "example.html",
                    "capture_sha256": "0" * 64,
                    "collected_at_tashkent": "2026-01-01T00:00:00+05:00",
                }
            )
    return pd.DataFrame(rows)


class PanelTests(unittest.TestCase):
    def test_validate_copy_order_and_null_predictor(self):
        panel = sample_panel().sample(frac=1, random_state=3)
        panel.loc[panel.index[0], "rating_start"] = np.nan
        original = panel.copy(deep=True)
        result = solution.validate_panel(panel)
        pd.testing.assert_frame_equal(panel, original)
        self.assertEqual(len(result), 40)
        self.assertEqual(str(result.interval_start.dtype), "datetime64[ns, Asia/Tashkent]")
        self.assertTrue(result.interval_start.is_monotonic_increasing)

    def test_duplicate_intervals_rejected(self):
        panel = sample_panel()
        with self.assertRaises(ValueError):
            solution.validate_panel(pd.concat([panel, panel.iloc[[0]]]))

    def test_overlap_and_negative_target_rejected(self):
        panel = sample_panel()
        panel.loc[1, "interval_start"] = panel.loc[0, "interval_start"] + pd.Timedelta(hours=12)
        with self.assertRaises(ValueError):
            solution.validate_panel(panel)
        panel = sample_panel()
        panel.loc[0, "sales_units"] = -1
        with self.assertRaises(ValueError):
            solution.validate_panel(panel)

    def test_exact_counter_has_one_less_interval(self):
        times = pd.date_range("2025-01-01", periods=21, tz="Asia/Tashkent")
        result = solution.sales_from_cumulative(times, np.arange(21) * 3)
        self.assertEqual(len(result), 20)
        np.testing.assert_array_equal(result.sales_units, np.full(20, 3))
        self.assertEqual(result.interval_end.iloc[-1], times[-1])

    def test_counter_reset_and_time_order_rejected(self):
        with self.assertRaises(ValueError):
            solution.sales_from_cumulative(["2025-01-01", "2025-01-02"], [4, 2])
        with self.assertRaises(ValueError):
            solution.sales_from_cumulative(["2025-01-02", "2025-01-01"], [2, 4])

    def test_common_chronological_split(self):
        train, test = solution.split_panel(sample_panel(), test_intervals=4)
        self.assertEqual(train.groupby("product_id").size().tolist(), [16, 16])
        self.assertEqual(test.groupby("product_id").size().tolist(), [4, 4])
        self.assertLessEqual(train.interval_end.max(), test.interval_start.min())

    def test_unaligned_product_intervals_rejected(self):
        panel = sample_panel()
        mask = panel.product_id.eq("beta")
        panel.loc[mask, "interval_start"] += pd.Timedelta(days=1)
        panel.loc[mask, "interval_end"] += pd.Timedelta(days=1)
        with self.assertRaises(ValueError):
            solution.split_panel(panel)

    def test_curve_shape_and_units(self):
        values = solution.demand_function(np.array([[1, 2], [0, 1]], dtype=float), 20, 1, np.log(2))
        np.testing.assert_allclose(values, [20, 20])
        with self.assertRaises(ValueError):
            solution.demand_function([[0], [0]], 20, 1, 0)

    def test_metrics_hand_check(self):
        result = solution.regression_metrics([2, 5], [3, 3])
        self.assertAlmostEqual(result["mae"], 1.5)
        self.assertAlmostEqual(result["rmse"], np.sqrt(2.5))
        self.assertEqual(result["n"], 2)

    def test_curve_fit_on_new_data(self):
        panel = sample_panel(40).query("product_id=='alpha'").copy()
        panel["sales_units"] = np.rint(50 * (panel.price_start / 100) ** (-1.7) * np.exp(0.2 * panel.is_weekend)).astype(int)
        fit = solution.fit_sales_curve(panel)
        prediction = solution.predict_sales(panel, fit)
        self.assertLess(float(np.mean(np.abs(prediction - panel.sales_units))), 0.5)
        self.assertEqual(np.asarray(fit["covariance"]).shape, (3, 3))

    def test_naive_timestamps_and_boolean_counts_rejected(self):
        panel = sample_panel()
        panel["collected_at_tashkent"] = "2026-01-01T00:00:00"
        with self.assertRaises(ValueError):
            solution.validate_panel(panel)
        with self.assertRaises(ValueError):
            solution.validate_panel(sample_panel(), min_intervals=True)
        with self.assertRaises(ValueError):
            solution.split_panel(sample_panel(), test_intervals=True)

    @unittest.skipUnless(importlib.util.find_spec("playwright"), "Install requirements.txt: Playwright is required")
    def test_controlled_collection_failure_has_manifest(self):
        from unittest.mock import patch

        with TemporaryDirectory() as tmp:
            with patch("playwright.sync_api.sync_playwright", side_effect=RuntimeError("controlled failure")), self.assertRaises(RuntimeError):
                solution.collect_history("http://127.0.0.1/teaching", tmp)
            manifests = list(Path(tmp).glob("*/manifest.json"))
            self.assertEqual(len(manifests), 1)
            manifest = json.loads(manifests[0].read_text())
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["captures"], [])
            self.assertIn("controlled failure", manifest["error_message"])

    def test_saved_evidence_replays_and_detects_tampering(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            raw = directory / "rendered.html"
            records = json.loads(sample_panel().to_json(orient="records", date_format="iso"))
            content = "<table>" + "".join('<tr data-testid="history-row" data-record="' + html.escape(json.dumps(row), quote=True) + '"></tr>' for row in records) + "</table>"
            raw.write_text(content, encoding="utf-8")
            manifest = {
                "status": "complete",
                "source_kind": "teaching_fixture",
                "captures": [
                    {"path": str(raw), "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(), "rows": 40, "collected_at_tashkent": "2026-01-01T00:00:00+05:00", "url": "http://127.0.0.1/teaching"}
                ],
            }
            path = directory / "manifest.json"
            path.write_text(json.dumps(manifest))
            result = solution.replay_history(path)
            self.assertEqual(len(result), 40)
            raw.write_text(content + "changed")
            with self.assertRaises(ValueError):
                solution.replay_history(path)


@unittest.skipUnless(importlib.util.find_spec("sqlalchemy"), "Install requirements.txt: SQLAlchemy is required")
class StoreTests(unittest.TestCase):
    def test_replay_and_transaction_rollback(self):
        with TemporaryDirectory() as tmp:
            engine = solution.create_store(Path(tmp) / "test.sqlite")
            try:
                panel = sample_panel()
                self.assertEqual(solution.store_panel(engine, panel), {"inserted": 40, "existing": 0})
                self.assertEqual(solution.store_panel(engine, panel), {"inserted": 0, "existing": 40})
                new = panel.iloc[[0]].copy()
                new["product_id"] = "aaa-new"
                new["product_name"] = "aaa new product"
                changed = panel.iloc[[-1]].copy()
                changed["sales_units"] += 1
                with self.assertRaises(ValueError):
                    solution.store_panel(engine, pd.concat([new, changed]))
                extracted = solution.extract_panel(engine)
                self.assertEqual(len(extracted), 40)
                self.assertNotIn("aaa-new", extracted.product_id.tolist())
            finally:
                engine.dispose()

    def test_incremental_overlap_rejected_without_new_row(self):
        engine = solution.create_store(":memory:")
        try:
            panel = sample_panel()
            solution.store_panel(engine, panel)
            overlap = panel.iloc[[0]].copy()
            overlap["interval_start"] += pd.Timedelta(hours=12)
            overlap["interval_end"] += pd.Timedelta(hours=12)
            with self.assertRaises(ValueError):
                solution.store_panel(engine, overlap)
            self.assertEqual(len(solution.extract_panel(engine)), 40)
        finally:
            engine.dispose()

    def test_incremental_source_kind_change_rejected(self):
        engine = solution.create_store(":memory:")
        try:
            panel = sample_panel()
            solution.store_panel(engine, panel)
            added = panel.iloc[[0]].copy()
            added["interval_start"] += pd.Timedelta(days=20)
            added["interval_end"] += pd.Timedelta(days=20)
            added["source_kind"] = "other_measurement"
            with self.assertRaises(ValueError):
                solution.store_panel(engine, added)
            self.assertEqual(len(solution.extract_panel(engine)), 40)
        finally:
            engine.dispose()

    def test_foreign_keys_enabled(self):
        from sqlalchemy import text
        from sqlalchemy.exc import IntegrityError

        engine = solution.create_store(":memory:")
        try:
            with engine.connect() as conn:
                self.assertEqual(conn.execute(text("PRAGMA foreign_keys")).scalar_one(), 1)
            with self.assertRaises(IntegrityError):  # noqa: SIM117
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            "INSERT INTO observations (product_id,interval_start,interval_end,sales_units,is_weekend,is_holiday,source_kind,raw_path) VALUES ('orphan','2025-01-01','2025-01-02',1,0,0,'teaching_fixture','missing')"
                        )
                    )
        finally:
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
