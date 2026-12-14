from datetime import date

from conftest import FakeYF, load_app, trading_days

app = load_app("next_trading_day")


def market(last_day):
    days = trading_days(date(2026, 11, 1), last_day)
    return FakeYF({t: {d: 100.0 for d in days} for t in app.NIFTY_50})


def test_scores_today_after_close(monkeypatch):
    monkeypatch.setattr(app, "yf", market(date(2026, 12, 14)))
    scan = app.get_session_snapshot(date(2026, 12, 14), "2026-12-14T16:15:00+05:30")
    assert scan["completed_session"] == "2026-12-14"
    assert scan["with_bar"] == len(app.NIFTY_50)
    assert {row["previous_session_date"] for row in scan["rows"]} == {"2026-12-11"}


def test_does_not_score_today_before_close_is_published(monkeypatch):
    monkeypatch.setattr(app, "yf", market(date(2026, 12, 11)))  # no 14 Dec bars yet
    scan = app.get_session_snapshot(date(2026, 12, 14), "2026-12-14T16:15:00+05:30")
    assert scan["completed_session"] == "2026-12-11"
    assert scan["with_bar"] == 0


def test_holiday_is_skipped(monkeypatch):
    monkeypatch.setattr(app, "yf", market(date(2026, 11, 25)))
    scan = app.get_session_snapshot(date(2026, 11, 24), "2026-11-24T16:15:00+05:30")
    assert scan["completed_session"] == "2026-11-23"
    assert scan["with_bar"] == 0
