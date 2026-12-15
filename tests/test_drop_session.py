import json
from datetime import date, timedelta

import pytest

from common import drop_session as ds

HOLIDAYS, YEARS = ds.load_holidays()


def store(files):
    """read_json over {date: report-or-None}; keys are built the production way."""
    by_key = {ds.evening_key(day): report for day, report in files.items()}
    return lambda key: by_key.get(key)


def completed(day, tickers=("A.NS",), **extra):
    report = {"session_date": day.isoformat(),
              "candidates": [{"ticker": t, "drop_rank": i + 1} for i, t in enumerate(tickers)]}
    report.update(extra)
    return report


def choose(today, files):
    return ds.choose_drop_session(store(files), today)


# ---- holiday file ----

def test_holiday_file_has_24_nov_2026_and_only_weekdays():
    assert date(2026, 11, 24) in HOLIDAYS
    assert 2026 in YEARS
    assert all(day.weekday() < 5 for day in HOLIDAYS)
    assert all(day.year in YEARS for day in HOLIDAYS)


def test_holiday_file_is_valid_json_with_source():
    data = json.loads(ds.HOLIDAYS_PATH.read_text(encoding="utf-8"))
    assert "NSE" in data["source"]


def test_non_trading_day():
    assert ds.is_non_trading_day(date(2026, 12, 12), HOLIDAYS, YEARS) is True   # Saturday
    assert ds.is_non_trading_day(date(2026, 11, 24), HOLIDAYS, YEARS) is True   # holiday
    assert ds.is_non_trading_day(date(2026, 12, 14), HOLIDAYS, YEARS) is False
    assert ds.is_non_trading_day(date(2027, 1, 4), HOLIDAYS, YEARS) is None     # year not covered


# ---- walking back ----

def test_tuesday_takes_monday():
    choice = choose(date(2026, 12, 15), {date(2026, 12, 14): completed(date(2026, 12, 14)),
                                        date(2026, 12, 11): completed(date(2026, 12, 11))})
    assert choice.kind == ds.EVENING_FILE
    assert choice.session == date(2026, 12, 14)
    assert choice.key == "2026/12/14/next_trading_day_report.json"


def test_monday_skips_weekend():
    choice = choose(date(2026, 12, 14), {date(2026, 12, 11): completed(date(2026, 12, 11))})
    assert (choice.kind, choice.session) == (ds.EVENING_FILE, date(2026, 12, 11))


def test_day_after_holiday_skips_it():
    choice = choose(date(2026, 11, 25), {date(2026, 11, 23): completed(date(2026, 11, 23))})
    assert (choice.kind, choice.session) == (ds.EVENING_FILE, date(2026, 11, 23))


def test_skipped_file_on_holiday_is_walked_past():
    files = {date(2026, 11, 24): {"status": "SKIPPED", "session_date": "2026-11-24"},
             date(2026, 11, 23): completed(date(2026, 11, 23))}
    assert choose(date(2026, 11, 25), files).session == date(2026, 11, 23)


def test_explicit_completed_status_and_zero_candidates():
    files = {date(2026, 12, 14): completed(date(2026, 12, 14), tickers=(), status="COMPLETED"),
             date(2026, 12, 11): completed(date(2026, 12, 11))}
    choice = choose(date(2026, 12, 15), files)
    assert (choice.kind, choice.session) == (ds.EVENING_FILE, date(2026, 12, 14))
    assert choice.report["candidates"] == []


@pytest.mark.parametrize("bad", [
    None,
    {"status": "FAILED", "session_date": "2026-12-14"},
    {"status": "SKIPPED", "session_date": "2026-12-14"},
    {"session_date": "2026-12-11", "candidates": []},   # wrong date
])
def test_trading_day_without_completed_file_is_an_error_not_older_stocks(bad):
    files = {date(2026, 12, 14): bad, date(2026, 12, 11): completed(date(2026, 12, 11))}
    choice = choose(date(2026, 12, 15), files)
    assert choice.kind == ds.ERROR
    assert choice.session == date(2026, 12, 14)
    assert choice.key == "2026/12/14/next_trading_day_report.json"
    assert "2026/12/14/next_trading_day_report.json" in choice.reason


def test_uncovered_year_weekday_is_an_error():
    # 2027 is not in the holiday file yet: a missing weekday file cannot be called a holiday.
    files = {date(2026, 12, 31): completed(date(2026, 12, 31))}
    choice = choose(date(2027, 1, 2), files)   # Saturday; walks to Fri 1 Jan 2027
    assert choice.kind == ds.ERROR
    assert "does not cover" in choice.reason


def test_no_evening_files_at_all_falls_back_to_yahoo():
    choice = choose(date(2026, 12, 15), {})
    assert choice.kind == ds.YAHOO_FALLBACK
    assert choice.session is None


def test_only_looks_back_ten_days():
    old = date(2026, 12, 15) - timedelta(days=11)
    choice = choose(date(2026, 12, 15), {old: completed(old)})
    assert choice.kind == ds.YAHOO_FALLBACK
