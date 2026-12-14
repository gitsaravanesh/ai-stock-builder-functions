from datetime import date, datetime

import pytest

from common.market_session import (
    IST,
    download_daily,
    latest_completed_session,
    session_move,
)
from conftest import FakeYF, bars_frame, trading_days

SESSIONS = trading_days(date(2026, 10, 1), date(2026, 12, 31))


def at(day, hh=7, mm=30):
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=IST)


@pytest.mark.parametrize("run_day, expected", [
    (date(2026, 12, 15), date(2026, 12, 14)),  # Tue -> Mon
    (date(2026, 12, 14), date(2026, 12, 11)),  # Mon -> Fri
    (date(2026, 12, 11), date(2026, 12, 10)),  # Fri -> Thu
    (date(2026, 11, 25), date(2026, 11, 23)),  # Wed -> Mon; 24 Nov was an NSE holiday
])
def test_morning_drop_session(run_day, expected):
    assert latest_completed_session(SESSIONS, at(run_day)) == expected


def test_morning_ignores_a_bar_dated_today():
    # Yahoo can show a pre-open row for today; it is not a completed session.
    assert latest_completed_session(SESSIONS, at(date(2026, 12, 15))) == date(2026, 12, 14)
    assert date(2026, 12, 15) in SESSIONS


def test_morning_uses_ist_date_not_utc():
    # 07:30 IST on 15 Dec is 02:00 UTC on 15 Dec, and 00:30 IST is still 14 Dec in UTC.
    early = datetime(2026, 12, 15, 0, 30, tzinfo=IST)
    assert latest_completed_session(SESSIONS, early) == date(2026, 12, 14)
    utc_input = "2026-12-15T02:00:00+00:00"  # 07:30 IST
    assert latest_completed_session(SESSIONS, utc_input) == date(2026, 12, 14)


def test_after_close_includes_today_only_after_1545():
    day = date(2026, 12, 14)
    assert latest_completed_session(SESSIONS, at(day, 16, 0), include_today=True) == day
    assert latest_completed_session(SESSIONS, at(day, 15, 0), include_today=True) == date(2026, 12, 11)
    # Holiday: no bar today, so the previous session is returned (caller then skips).
    holiday = date(2026, 11, 24)
    assert latest_completed_session(SESSIONS, at(holiday, 16, 0), include_today=True) == date(2026, 11, 23)


def test_bug_reproduction_missing_latest_bar():
    # What production saw on 11 Dec: data ending 9 Dec gives the wrong session.
    stale = [d for d in SESSIONS if d <= date(2026, 12, 9)]
    assert latest_completed_session(stale, at(date(2026, 12, 11))) == date(2026, 12, 9)


def test_no_sessions():
    assert latest_completed_session([], at(date(2026, 12, 15))) is None


def test_download_daily_requests_through_today_with_exclusive_end():
    yf = FakeYF({"X.NS": {d: 100.0 for d in SESSIONS}})
    frame = download_daily("X.NS", date(2026, 12, 15), lookback_days=10, yf_module=yf)
    call = yf.calls[0]
    assert call["start"] == "2026-12-05"
    assert call["end"] == "2026-12-16"  # exclusive, so 15 Dec is included
    assert call["period"] is None
    assert frame.index[-1].date() == date(2026, 12, 15)


def test_session_move_uses_previous_available_session():
    history = bars_frame({date(2026, 11, 20): 100.0, date(2026, 11, 23): 98.0, date(2026, 11, 25): 99.0})
    move = session_move(history, date(2026, 11, 25))
    assert move["previous_session_date"] == "2026-11-23"
    assert move["change_percent"] == pytest.approx(1.02, abs=0.01)
    assert session_move(history, date(2026, 11, 24)) is None
