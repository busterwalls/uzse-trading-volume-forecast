"""Adapter for the Tashkent Republican Stock Exchange (UZSE), page https://www.uzse.uz/isu_infos/STK.

What one row means (see REPORT.md section 1 for the decision record):
  * one row of the daily table  = one TRADING DAY of one security;
  * sales_units                 = "Кол-во ЦБ", the number of shares traded that day;
  * price_start                 = the PREVIOUS trading day's closing price, because the day's own
                                  close is only known at the end of the interval;
  * rating / review count       = not published, kept missing (never zero).

Order of work:  collect_uzse() (Playwright) -> raw HTML + manifest.json
                replay_uzse()  (no browser)  -> same panel from the retained files
                parse_daily_page() / page_checks() / panel_from_captures() do the real extraction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

from src import project

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "project.json"
REQUIRED_CONFIG_KEYS = (
    "source_url", "source_kind", "timezone", "securities", "window", "browser", "holidays",
    "holidays_verified_through", "min_intervals_per_product", "test_intervals", "future_intervals",
    "changed_price_scenario",
)


def load_config(path=None) -> dict:
    """Read and check config/project.json: the one place for the source, securities, window, holidays and run settings."""
    path = Path(path or CONFIG_PATH)
    if not path.exists():
        raise FileNotFoundError(f"configuration file not found: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"{path.name} lacks keys: {missing}")
    if config["timezone"] != project.TZ:
        raise ValueError(f"{path.name}: timezone {config['timezone']!r} differs from the project timezone {project.TZ!r}")
    securities = config["securities"]
    if not isinstance(securities, dict) or not securities or not all(isinstance(v, str) and v for v in securities.values()):
        raise ValueError(f"{path.name}: 'securities' must map every ticker to its ISIN")
    for key in ("min_intervals_per_product", "test_intervals", "future_intervals"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{path.name}: {key} must be a positive integer, got {value!r}")
    change = config["changed_price_scenario"]
    if isinstance(change, bool) or not isinstance(change, (int, float)) or change <= -1:
        raise ValueError(f"{path.name}: changed_price_scenario must be a number above -1, got {change!r}")
    for day in [*config["holidays"], config["holidays_verified_through"]]:
        date.fromisoformat(day)  # a malformed date fails here, not in the middle of a run
    return config


CONFIG = load_config()
BASE_URL = CONFIG["source_url"]
SOURCE_KIND = CONFIG["source_kind"]
ATTRIBUTION = f"Source: {CONFIG.get('source_name', 'UZSE')}, https://www.uzse.uz"
PRODUCTS = {ticker: {"isin": isin} for ticker, isin in CONFIG["securities"].items()}

# Official non-working weekdays (calendar jurisdiction: Uzbekistan, which is also the exchange's jurisdiction).
# Basis: the presidential decree "On establishing additional non-working days and rescheduling days off during
# the period of official holidays in 2026" (31 Aug as an extra day off; Saturday 12 Dec moved to Thursday 31 Dec),
# reported by kun.uz (2025-12-25); the statutory holidays 1 Sep, 1 Oct and 8 Dec listed by calend.ru and spot.uz.
# The same URLs are cited in REPORT.md. Extend the "holidays" section of config/project.json (and
# "holidays_verified_through") when a run reaches further. Saturday 12 Dec 2026 is a transferred working day for
# five-day-week employees; the calendar here still treats every Saturday and Sunday as closed.
OFFICIAL_HOLIDAYS = {date.fromisoformat(day): reason for day, reason in CONFIG["holidays"].items()}


def holiday_coverage_note(last_day: date):
    """None if the holiday list was checked up to last_day, else a sentence saying what to check."""
    verified = date.fromisoformat(CONFIG["holidays_verified_through"])
    if last_day <= verified:
        return None
    return (
        f"the holiday list in config/project.json was verified only through {verified.isoformat()}; "
        f"check the official non-working days up to {last_day.isoformat()} and extend it before trusting the calendar"
    )


@dataclass(frozen=True)
class Window:
    """Which days to request from the site.

    rolling: the last `months` calendar months, ending on the last COMPLETED day (yesterday, Tashkent time).
             Nothing is typed by hand: the dates come from the clock. A capture day's own totals are still
             provisional, which is why the window stops the day before.
    fixed:   explicit DD.MM.YYYY begin and end (reproducible re-collection of one exact window).
    """

    mode: str = "rolling"
    months: int = 3
    begin: str | None = None
    end: str | None = None

    def __post_init__(self):
        if self.mode == "rolling":
            if isinstance(self.months, bool) or not isinstance(self.months, int) or not 1 <= self.months <= 12:
                raise ValueError(f"months must be an integer from 1 to 12, got {self.months!r}")
        elif self.mode == "fixed":
            if not (self.begin and self.end) or parse_date(self.begin) > parse_date(self.end):
                raise ValueError(f"fixed window needs begin <= end (DD.MM.YYYY), got {self.begin!r}, {self.end!r}")
        else:
            raise ValueError(f"window mode must be 'rolling' or 'fixed', got {self.mode!r}")

    @classmethod
    def rolling(cls, months: int = 3) -> "Window":
        return cls(mode="rolling", months=months)

    @classmethod
    def fixed(cls, begin: str, end: str) -> "Window":
        return cls(mode="fixed", begin=begin, end=end)

    @classmethod
    def from_config(cls, section: dict) -> "Window":
        mode = section.get("mode", "rolling")
        if mode == "fixed":
            return cls.fixed(section["fixed_begin"], section["fixed_end"])
        if mode == "rolling":
            return cls.rolling(section.get("months", 3))
        raise ValueError(f"window mode must be 'rolling' or 'fixed', got {mode!r}")

    def resolve(self, now=None) -> tuple[str, str]:
        """(begin, end) as DD.MM.YYYY. `now` must be timezone-aware; default = the clock in Asia/Tashkent."""
        if self.mode == "fixed":
            return self.begin, self.end
        moment = pd.Timestamp.now(tz=project.TZ) if now is None else pd.Timestamp(now)
        if moment.tzinfo is None:
            raise ValueError("now must carry a timezone")
        last_completed = moment.tz_convert(project.TZ).normalize().tz_localize(None) - pd.Timedelta(days=1)
        first = last_completed - pd.DateOffset(months=self.months)
        return first.strftime("%d.%m.%Y"), last_completed.strftime("%d.%m.%Y")


def default_window() -> Window:
    """The window of config/project.json (rolling three months unless the file says otherwise)."""
    return Window.from_config(CONFIG["window"])


DAILY_ROWS = 'table.rating-table:has(th[data-k="date"]) tbody tr'


# --------------------------------------------------------------------------- small parsing helpers
def parse_date(text: str) -> date:
    """DD.MM.YYYY -> date. Anything else is an error, never a guess."""
    try:
        return datetime.strptime(text.strip(), "%d.%m.%Y").date()
    except ValueError as exc:
        raise ValueError(f"not a DD.MM.YYYY date: {text!r}") from exc


def parse_number(text: str) -> float:
    """'12,899' -> 12899.0, '589.99' -> 589.99. Thousands commas only; letters are rejected."""
    cleaned = re.sub(r"\s", "", text).replace(",", "")  # \s also covers newlines and no-break spaces
    if not re.fullmatch(r"\d+(\.\d+)?", cleaned):
        raise ValueError(f"not a plain number: {text!r}")
    return float(cleaned)


def parse_signed_change(text: str, css_class: str) -> float:
    """The change cell holds an arrow and an unsigned number; the CSS class carries the sign."""
    number = parse_number(re.sub(r"[▲▼+\-−]", "", text))
    classes = css_class.split()
    if "price-up" in classes:
        return number
    if "price-down" in classes:
        return -number
    if number != 0:
        raise ValueError(f"nonzero change {text!r} without price-up/price-down class")
    return 0.0


# --------------------------------------------------------------------------- HTML parser (stdlib)
class _PageParser(HTMLParser):
    """Single pass over the saved page: header spans, date inputs, tables, KPI list, row total."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta, self.inputs, self.tables = {}, {}, []
        # Every period-summary block on the page, in document order. The one that belongs to the daily table
        # is the last block BEFORE that table (see parse_daily_page). Until 24.11.2026 the daily block was
        # <section id="uzse-tr-days">; by 28.11.2026 the site had dropped that id, so the id is no longer used.
        self.kpi_blocks: list[list[tuple[str, str]]] = []
        self.sum_blocks: list[int | None] = []
        self._table = self._row = self._cell = None
        self._span = None
        self._span_buf = []
        self._in_kpi = self._in_sum = self._in_b = False
        self._li = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        if tag == "span" and self._span is None and any(c in ("tick", "isin", "pname") for c in classes):
            self._span = next(c for c in classes if c in ("tick", "isin", "pname"))
            self._span_buf = []
        elif tag == "input" and a.get("id") in ("begin-date", "end-date", "isu-cd"):
            self.inputs[a["id"]] = a.get("value", "")
        elif tag == "table":
            # remember how many summary blocks came before this table
            self._table = {"headers": [], "rows": [], "kpi_before": len(self.kpi_blocks),
                           "sum_before": len(self.sum_blocks)}
        elif tag == "tr" and self._table is not None:
            self._row = {"attrs": a, "cells": []}
        elif tag == "th" and self._table is not None:
            self._table["headers"].append(a.get("data-k"))
        elif tag == "td" and self._row is not None:
            self._cell = {"class": a.get("class") or "", "text": []}
        elif tag == "ul" and "uzse-tr__kpi" in classes:
            self._in_kpi = True
            self.kpi_blocks.append([])
        elif tag == "li" and self._in_kpi:
            self._li = {"label": [], "value": []}
        elif tag == "b" and (self._li is not None or self._in_sum):
            self._in_b = True
        elif tag == "p" and "uzse-tr__sum" in classes:
            self._in_sum = True
            self.sum_blocks.append(None)

    def handle_endtag(self, tag):
        if tag == "span" and self._span is not None:
            self.meta.setdefault(self._span, "".join(self._span_buf).strip())
            self._span = None
        elif tag == "td" and self._cell is not None and self._row is not None:
            self._row["cells"].append({"class": self._cell["class"], "text": "".join(self._cell["text"]).strip()})
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            if self._row["cells"]:
                self._table["rows"].append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None
        elif tag == "li" and self._li is not None:
            self.kpi_blocks[-1].append(("".join(self._li["label"]).strip(), "".join(self._li["value"]).strip()))
            self._li = None
        elif tag == "ul":
            self._in_kpi = False
        elif tag == "b":
            self._in_b = False
        elif tag == "p":
            self._in_sum = False

    def handle_data(self, data):
        if self._span is not None:
            self._span_buf.append(data)
        if self._cell is not None:
            self._cell["text"].append(data)
        if self._li is not None:
            (self._li["value"] if self._in_b else self._li["label"]).append(data)
        if self._in_sum and self._in_b and self.sum_blocks[-1] is None:
            digits = re.sub(r"\D", "", data)
            if digits:
                self.sum_blocks[-1] = int(digits)


@dataclass
class ParsedPage:
    ticker: str
    isin: str
    issuer: str
    begin_input: str
    end_input: str
    rows: pd.DataFrame  # trade_date, close, change, units, turnover_uzs  (ascending dates)
    kpi: dict = field(default_factory=dict)
    total_days: int | None = None


def parse_daily_page(html: str) -> ParsedPage:
    """Extract the daily-results table plus the page's own period summary from one saved page."""
    parser = _PageParser()
    parser.feed(html)
    daily = [t for t in parser.tables if t["headers"][:1] == ["date"]]
    if len(daily) != 1:
        raise ValueError(f"expected exactly one daily table, found {len(daily)}")
    records = []
    for row in daily[0]["rows"]:
        cells = row["cells"]
        if len(cells) != 5:
            raise ValueError(f"daily row has {len(cells)} cells, expected 5")
        units = parse_number(cells[3]["text"])
        if units != int(units):
            raise ValueError(f"share count is not a whole number: {cells[3]['text']!r}")
        records.append(
            {
                "trade_date": parse_date(cells[0]["text"]),
                "close": parse_number(cells[1]["text"]),
                "change": parse_signed_change(cells[2]["text"], cells[2]["class"]),
                "units": int(units),
                "turnover_uzs": parse_number(cells[4]["text"]),
            }
        )
    if not records:
        raise ValueError("daily table has no rows")
    rows = pd.DataFrame(records).sort_values("trade_date").reset_index(drop=True)
    if rows["trade_date"].duplicated().any():
        raise ValueError("duplicate trading dates in the daily table")
    for key in ("tick", "isin", "pname"):
        if not parser.meta.get(key):
            raise ValueError(f"page header lacks {key}")
    # the period summary of the daily table = the last summary block before that table
    k, n = daily[0]["kpi_before"], daily[0]["sum_before"]
    kpi = dict(parser.kpi_blocks[k - 1]) if k else {}
    total_days = parser.sum_blocks[n - 1] if n else None
    return ParsedPage(
        ticker=parser.meta["tick"],
        isin=parser.meta["isin"],
        issuer=parser.meta["pname"],
        begin_input=parser.inputs.get("begin-date", ""),
        end_input=parser.inputs.get("end-date", ""),
        rows=rows,
        kpi=kpi,
        total_days=total_days,
    )


def _kpi_value(kpi: dict, prefix: str) -> str:
    for label, value in kpi.items():
        if label.startswith(prefix):
            return value
    raise ValueError(f"page summary lacks {prefix!r}")


def page_checks(page: ParsedPage) -> list[dict]:
    """Compare what we parsed with the summary the site prints for the same period.

    This is a completeness check: a hidden or missing row would change at least one number.
    """
    rows = page.rows
    low, high = (parse_number(x) for x in _kpi_value(page.kpi, "Цена закрытия").split("–"))
    up, down, flat = (int(x) for x in _kpi_value(page.kpi, "Дни").split("/"))
    change = np.sign(rows["change"].to_numpy())
    checks = [
        ("row_count", page.total_days, len(rows)),
        ("total_units", parse_number(_kpi_value(page.kpi, "Кол-во ЦБ")), float(rows["units"].sum())),
        ("total_turnover_uzs", parse_number(_kpi_value(page.kpi, "Объём торгов")), float(rows["turnover_uzs"].sum())),
        ("min_close", low, float(rows["close"].min())),
        ("max_close", high, float(rows["close"].max())),
        ("up_days", up, int((change > 0).sum())),
        ("down_days", down, int((change < 0).sum())),
        ("flat_days", flat, int((change == 0).sum())),
    ]
    out = []
    for name, shown, parsed in checks:
        tolerance = 0.01 * len(rows) if name == "total_turnover_uzs" else 0.0
        out.append({"check": name, "page": shown, "parsed": parsed, "ok": shown is not None and abs(shown - parsed) <= tolerance})
    # the change column must equal the difference of consecutive closes
    diffs = rows["close"].diff().iloc[1:].round(6).to_numpy()
    mismatches = int((np.abs(diffs - rows["change"].iloc[1:].round(6).to_numpy()) > 1e-6).sum())
    out.append({"check": "change_equals_close_difference", "page": 0, "parsed": mismatches, "ok": mismatches == 0})
    return out


def assert_page_ok(page: ParsedPage, begin: str, end: str) -> None:
    """Raise if the page is not the requested window or its numbers do not reconcile."""
    # uzse.uz echoes the end date one day later than requested (pilot: link end_date=25.11.2026, field 26.11.2026),
    # so both forms are accepted. The row check below still rejects any row after the requested end.
    end_shown_ok = page.end_input in (end, (parse_date(end) + timedelta(days=1)).strftime("%d.%m.%Y"))
    if page.begin_input != begin or not end_shown_ok:
        raise RuntimeError(f"page shows window {page.begin_input}-{page.end_input}, requested {begin}-{end}")
    bad = [c for c in page_checks(page) if not c["ok"]]
    if bad:
        raise RuntimeError(f"{page.ticker}: page summary does not reconcile with parsed rows: {bad}")
    first, last = page.rows["trade_date"].iloc[0], page.rows["trade_date"].iloc[-1]
    if first < parse_date(begin) or last > parse_date(end):
        raise RuntimeError(f"{page.ticker}: rows {first}..{last} fall outside the requested window")


# --------------------------------------------------------------------------- calendar
def day_flags(day: date) -> tuple[int, int]:
    """(is_weekend, is_holiday) for one calendar day; Uzbek weekend = Saturday and Sunday."""
    return int(day.weekday() >= 5), int(day in OFFICIAL_HOLIDAYS)


def calendar_audit(dates_by_ticker: dict[str, set], begin: str, end: str) -> pd.DataFrame:
    """One row per calendar day of the window explaining why it is (not) in the panel."""
    first, last = parse_date(begin), parse_date(end)
    records = []
    day = first
    while day <= last:
        weekend, holiday = day_flags(day)
        present = sorted(t for t, ds in dates_by_ticker.items() if day in ds)
        if len(present) == len(dates_by_ticker):
            status = "traded_by_all"
        elif present:
            status = "traded_by_some_excluded_from_aligned_panel"
        elif weekend:
            status = "weekend_closed"
        elif holiday:
            status = "official_holiday_closed"
        else:
            status = "unexplained_weekday_gap"
        records.append(
            {
                "date": day.isoformat(),
                "weekday": day.strftime("%a"),
                "status": status,
                "traded_by": ",".join(present),
                "holiday_reason": OFFICIAL_HOLIDAYS.get(day, ""),
            }
        )
        day += timedelta(days=1)
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- panel
def _stamp(day: date) -> pd.Timestamp:
    return pd.Timestamp(day.isoformat(), tz=project.TZ)


def page_to_panel_rows(page: ParsedPage, *, source_url, raw_path, sha256, collected_at) -> pd.DataFrame:
    """Daily table -> canonical rows for one security.

    interval = the calendar day [00:00, next 00:00) in Asia/Tashkent; price_start = previous close.
    """
    rows = page.rows
    previous_close = rows["close"].shift(1)
    previous_close.iloc[0] = rows["close"].iloc[0] - rows["change"].iloc[0]  # recorded change of the first day
    out = []
    for row, prev in zip(rows.itertuples(index=False), previous_close):
        weekend, holiday = day_flags(row.trade_date)
        out.append(
            {
                "product_id": page.isin,
                "product_name": f"{page.ticker} - {page.issuer}",
                "seller_id": "UZSE",
                "variant": "share (STK)",
                "currency": "UZS",
                "interval_start": _stamp(row.trade_date),
                "interval_end": _stamp(row.trade_date + timedelta(days=1)),
                "price_start": float(prev),
                "rating_start": np.nan,
                "review_count_start": np.nan,
                "sales_units": int(row.units),
                "is_weekend": weekend,
                "is_holiday": holiday,
                "source_url": source_url,
                "source_kind": SOURCE_KIND,
                "raw_path": raw_path,
                "capture_sha256": sha256,
                "collected_at_tashkent": collected_at,
            }
        )
    return pd.DataFrame(out, columns=project.COLUMNS)


def panel_from_captures(captures: list[dict], run_dir: Path, *, begin: str, end: str):
    """Rebuild everything from retained files. Returns (panel, raw_daily_table, checks_table)."""
    frames, raw_frames, check_frames = [], [], []
    for capture in captures:
        full = run_dir / capture["path"]
        page = parse_daily_page(full.read_text(encoding="utf-8"))
        assert_page_ok(page, begin, end)
        if len(page.rows) != int(capture["rows"]):
            raise ValueError(f"{capture['path']}: {len(page.rows)} rows, manifest says {capture['rows']}")
        frames.append(
            page_to_panel_rows(
                page,
                source_url=capture["url"],
                raw_path=f"{run_dir.name}/{capture['path']}",
                sha256=capture["sha256"],
                collected_at=capture["collected_at_tashkent"],
            )
        )
        raw = page.rows.copy()
        raw.insert(0, "isin", page.isin)
        raw.insert(0, "ticker", page.ticker)
        raw_frames.append(raw)
        checks = pd.DataFrame(page_checks(page))
        checks.insert(0, "ticker", page.ticker)
        check_frames.append(checks)
    return (
        pd.concat(frames, ignore_index=True),
        pd.concat(raw_frames, ignore_index=True),
        pd.concat(check_frames, ignore_index=True),
    )


def align_common_days(panel: pd.DataFrame):
    """Keep only days observed for EVERY product (split_panel needs identical intervals).

    Returns (aligned_panel, excluded_rows) so every dropped row has a recorded reason.
    """
    counts = panel.groupby("interval_start")["product_id"].nunique()
    needed = panel["product_id"].nunique()
    common = counts[counts == needed].index
    keep = panel["interval_start"].isin(common)
    excluded = panel.loc[~keep, ["product_id", "interval_start"]].copy()
    excluded["reason"] = "day missing for another product; not part of the aligned panel"
    return panel.loc[keep].reset_index(drop=True), excluded.reset_index(drop=True)


# --------------------------------------------------------------------------- collection (Playwright)
def _capture_one(page, product: dict, begin: str, end: str, base_url: str, timeout_ms: int, log: list):
    """Real interaction: open the security page, type the dates, submit the form, show all rows."""
    page.goto(f"{base_url}?isu_cd={product['isin']}", wait_until="domcontentloaded", timeout=timeout_ms)
    page.wait_for_selector("#date-form", timeout=timeout_ms)
    # The page uses a jQuery datepicker. page.fill() changes only the visible text; the datepicker keeps its own
    # date and writes it back on blur/Escape, so the form was submitted with the default window.
    # So: type the date, then tell the datepicker the same date, close it, and check the field before submitting.
    for selector, value in (("#begin-date", begin), ("#end-date", end)):
        page.fill(selector, value)
        page.evaluate(
            """([sel, v]) => {
                const el = document.querySelector(sel);
                if (window.jQuery && jQuery.fn.datepicker) {
                    jQuery(el).datepicker('update', v);
                    jQuery(el).datepicker('hide');
                }
                el.blur();
                el.value = v;
                el.dispatchEvent(new Event('change', {bubbles: true}));
            }""",
            [selector, value],
        )
    typed = (page.input_value("#begin-date"), page.input_value("#end-date"))
    log.append({"event": "dates_typed", "isin": product["isin"], "begin": typed[0], "end": typed[1]})
    if typed != (begin, end):
        raise RuntimeError(f"date fields hold {typed[0]}-{typed[1]} after typing, requested {begin}-{end}")
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    try:
        with page.expect_navigation(wait_until="domcontentloaded", timeout=timeout_ms):
            page.click("#date-form button.btn.primary", timeout=min(timeout_ms, 10000))
    except PlaywrightTimeout:
        # a pop-up (e.g. the date picker) may cover the button; submit the same form the way Enter would
        log.append({"event": "click_timed_out_form_submitted_directly", "isin": product["isin"]})
        with page.expect_navigation(wait_until="domcontentloaded", timeout=timeout_ms):
            page.evaluate("document.querySelector('#date-form').requestSubmit()")
    page.wait_for_selector(DAILY_ROWS, state="attached", timeout=timeout_ms)
    selector = page.locator("#uzse-tr-per-d")
    if selector.count():
        selector.select_option("0")  # the "Все" (all rows) option of the page-size menu
        log.append({"event": "page_size_all_selected", "isin": product["isin"]})
    else:
        log.append({"event": "page_size_menu_missing", "isin": product["isin"]})
    total_rows = page.locator(DAILY_ROWS).count()
    visible_rows = page.eval_on_selector_all(DAILY_ROWS, "els => els.filter(e => !e.hidden).length")
    return total_rows, visible_rows


def collect_uzse(
    raw_dir,
    *,
    products=None,
    window=None,
    base_url=None,
    timeout_ms=None,
    retries=None,
    block_external=False,
    now=None,
):
    """Collect every security with Playwright and return (panel, raw_table, checks, run_dir).

    window: a Window (default: config/project.json). For a rolling window the dates are computed from `now`.
    Failure at any point writes manifest.json with status="failed" and re-raises.
    block_external=True aborts every request outside the page's own host (used by offline tests).
    """
    from playwright.sync_api import sync_playwright

    products = products or PRODUCTS
    window = window or default_window()
    base_url = base_url or BASE_URL
    timeout_ms = timeout_ms or CONFIG["browser"]["timeout_ms"]
    retries = CONFIG["browser"]["retries"] if retries is None else retries
    resolved_at = pd.Timestamp.now(tz=project.TZ) if now is None else pd.Timestamp(now)
    begin, end = window.resolve(resolved_at)
    run_dir = project._new_run_dir(raw_dir)
    manifest = {
        "status": "running",
        "adapter": "uzse",
        "source_kind": SOURCE_KIND,
        "history_dates_are_not_capture_dates": True,
        "requested_url": base_url,
        "requested_window": {
            "begin": begin,
            "end": end,
            "mode": window.mode,
            "months": window.months if window.mode == "rolling" else None,
            "resolved_at_tashkent": resolved_at.isoformat(),
        },
        "timezone_note": "UZSE dates are Tashkent calendar days (UTC+05:00); stored as Asia/Tashkent",
        "attribution": ATTRIBUTION,
        "started_at_tashkent": pd.Timestamp.now(tz=project.TZ).isoformat(),
        "captures": [],
        "log": [],
    }
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(**project._launch_options())
            try:
                context = browser.new_context(locale="ru-RU", timezone_id=project.TZ)
                if block_external:
                    host = re.sub(r"^https?://", "", base_url).split("/")[0]
                    context.route(
                        "**/*",
                        lambda route: route.continue_() if host in route.request.url else route.abort(),
                    )
                for ticker, product in products.items():
                    product = {**product, "ticker": ticker}
                    for attempt in range(1, retries + 2):
                        page = context.new_page()
                        page.set_default_timeout(timeout_ms)
                        try:
                            total_rows, visible_rows = _capture_one(
                                page, product, begin, end, base_url, timeout_ms, manifest["log"]
                            )
                            html = page.content()
                            name = f"uzse_{ticker}_{begin.replace('.', '')}_{end.replace('.', '')}.html"
                            (run_dir / name).write_text(html, encoding="utf-8")
                            parsed = parse_daily_page(html)
                            assert_page_ok(parsed, begin, end)
                            if parsed.isin != product["isin"]:
                                raise RuntimeError(f"page is {parsed.isin}, requested {product['isin']}")
                            if visible_rows != len(parsed.rows):
                                raise RuntimeError(f"{visible_rows} visible rows but {len(parsed.rows)} parsed rows")
                            manifest["captures"].append(
                                {
                                    "path": name,
                                    "sha256": project.file_sha256(run_dir / name),
                                    "rows": len(parsed.rows),
                                    "dom_rows": total_rows,
                                    "visible_rows": visible_rows,
                                    "ticker": ticker,
                                    "isin": product["isin"],
                                    "collected_at_tashkent": pd.Timestamp.now(tz=project.TZ).isoformat(),
                                    "url": page.url,
                                }
                            )
                            break
                        except Exception as exc:  # noqa: BLE001 - logged, retried, then re-raised
                            manifest["log"].append(
                                {"event": "attempt_failed", "ticker": ticker, "attempt": attempt, "error": str(exc)[:500]}
                            )
                            if attempt > retries:
                                raise
                        finally:
                            page.close()
            finally:
                browser.close()
        panel, raw_table, checks = panel_from_captures(manifest["captures"], run_dir, begin=begin, end=end)
        manifest.update(status="complete", finished_at_tashkent=pd.Timestamp.now(tz=project.TZ).isoformat())
        project._write_manifest(run_dir, manifest)
        return panel, raw_table, checks, run_dir
    except Exception as exc:
        manifest.update(
            status="failed",
            error_type=type(exc).__name__,
            error_message=str(exc),
            failed_at_tashkent=pd.Timestamp.now(tz=project.TZ).isoformat(),
        )
        project._write_manifest(run_dir, manifest)
        raise


def replay_uzse(manifest_path):
    """Rebuild panel, raw table and checks from retained files only (no browser, no network)."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("adapter") != "uzse":
        raise ValueError("manifest is not a complete uzse collection")
    for capture in manifest["captures"]:
        full = manifest_path.parent / capture["path"]
        if not full.exists():
            raise ValueError(f"capture file missing: {full}")
        if project.file_sha256(full) != capture["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {full.name}: evidence was modified")
    window = manifest["requested_window"]
    panel, raw_table, checks = panel_from_captures(
        manifest["captures"], manifest_path.parent, begin=window["begin"], end=window["end"]
    )
    return panel, raw_table, checks
