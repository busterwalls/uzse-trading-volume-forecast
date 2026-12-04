"""Original deterministic teaching archive; not real transaction data."""

import json
import math
import random
from datetime import date, timedelta
from pathlib import Path


def generate_rows():
    rng = random.Random(70508)
    rows = []
    start = date(2025, 1, 1)
    for pid, name, base_price, scale, beta in [
        ("canvas-t1", "Canvas T1 tablet 128 GB", 320, 43, 1.5),
        ("vector-n2", "Vector N2 laptop 16 GB", 780, 27, 1.1),
    ]:
        review_count = 230
        for i in range(84):
            day = start + timedelta(days=i)
            weekend = int(day.weekday() >= 5)
            holiday = int(day.isoformat() in ("2025-01-14", "2025-03-21"))
            price = round(base_price * (0.89 + 0.20 * rng.random()), 2)
            rating = round(max(1, min(5, 4.12 + 0.22 * math.sin(i / 9) + rng.uniform(-0.09, 0.09))), 2)
            expected = scale * (price / base_price) ** (-beta) * math.exp(0.19 * weekend + 0.10 * holiday)
            sales = max(0, round(expected + rng.gauss(0, 3.2)))
            rows.append(
                {
                    "product_id": pid,
                    "product_name": name,
                    "seller_id": "teaching-shop",
                    "variant": "standard",
                    "currency": "UNSPECIFIED",
                    "interval_start": day.isoformat() + "T00:00:00+05:00",
                    "interval_end": (day + timedelta(days=1)).isoformat() + "T00:00:00+05:00",
                    "price_start": price,
                    "rating_start": rating,
                    "review_count_start": review_count,
                    "sales_units": sales,
                    "is_weekend": weekend,
                    "is_holiday": holiday,
                    "source_kind": "teaching_fixture",
                }
            )
            review_count += max(0, round(sales * 0.07 + rng.random()))
    return sorted(rows, key=lambda r: (r["interval_start"], r["product_id"]))


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "site/archive.js"
    target.write_text("window.ARCHIVE = " + json.dumps(generate_rows(), indent=2) + ";\n", encoding="utf-8")
    print(target)
