import json
from datetime import date, datetime

import pytest

from common.market_session import IST
from conftest import FakeBedrock, FakeYF, load_app, trading_days

app = load_app("before_market")

OUTLOOK_14 = ["HEROMOTOCO.NS", "TRENT.NS", "ITC.NS", "INFY.NS", "SBIN.NS"]
P, M = app.PROBABILITY_KEY, app.MOVE_KEY


def series_through(last_day, drops=None):
    """Flat 100 closes for every trading day up to last_day; drops = {date: close}."""
    out = {d: 100.0 for d in trading_days(date(2021, 1, 1), last_day)}
    out.update(drops or {})
    return out


def market(last_day, drop_day, fallers):
    """Every Nifty 50 name (and ^NSEI) up to last_day; ``fallers`` drop 2% on drop_day."""
    series = {}
    for ticker in app.NIFTY_50 + ["^NSEI"]:
        drops = {drop_day: 98.0} if ticker in fallers else {}
        series[ticker] = series_through(last_day, drops)
    return FakeYF(series)


def outlook_report(session_day, tickers):
    return {
        "session_date": session_day.isoformat(),
        "stocks_eligible": len(tickers),
        "candidates": [{"ticker": t, "drop_rank": i + 1} for i, t in enumerate(tickers)],
    }


@pytest.fixture
def patched(monkeypatch, tmp_path):
    monkeypatch.setattr(app.time, "sleep", lambda *_: None)
    monkeypatch.setattr(app, "get_news", lambda *_: [])
    inputs = tmp_path / "in"

    def setup(yf, outlooks=()):
        monkeypatch.setattr(app, "yf", yf)
        for day, tickers in outlooks:
            path = inputs / day.strftime("%Y/%m/%d") / "next_trading_day_report.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(outlook_report(day, tickers)))
        return app.LocalStore(inputs, tmp_path / "out")

    return setup


def bedrock_answer():
    return FakeBedrock({"overall_score": 55, P: 55, M: -1.5, "expected_range_low_percent": -4,
                        "expected_range_high_percent": 1, "verdict": "WATCH", "risk_score": 40,
                        "key_risk": "k", "reasoning": "r"})


def test_uses_previous_evening_outlook(patched):
    # Run as Tue 15 Dec 07:30 IST, with 15 Dec's pre-open bar already present.
    yf = market(date(2026, 12, 15), date(2026, 12, 14), OUTLOOK_14)
    store = patched(yf, outlooks=[(date(2026, 12, 14), OUTLOOK_14)])
    report = app.main({"as_of": "2026-12-15T07:30:00+05:30"}, store=store, bedrock_client=bedrock_answer())

    assert report["status"] == "SUCCESS"
    assert report["market_data_date"] == "2026-12-14"
    assert report["drop_session_date"] == "2026-12-14"
    assert report["candidate_source"] == "2026/12/14/next_trading_day_report.json"
    assert report["analysed_tickers"] == OUTLOOK_14
    dataset = store.read_json("2026/12/15/stock_analysis_dataset.json")
    assert {r["market_snapshot"]["market_data_date"] for r in dataset} == {"2026-12-14"}
    for row in report["ranked_candidates"]:
        assert row["predicted_direction"] == "DOWN"
        assert row[P] == 45 and row["probability_adjusted"] is True
    # Prices were requested through today with an exclusive end, never with period=.
    assert all(call["period"] is None for call in yf.calls)
    assert any(call["end"] == "2026-12-16" for call in yf.calls)


def test_falls_back_to_screening_without_outlook(patched):
    fallers = ["RELIANCE.NS", "WIPRO.NS"]
    store = patched(market(date(2026, 12, 11), date(2026, 12, 10), fallers))
    report = app.main({"as_of": "2026-12-11T07:30:00+05:30"}, store=store, bedrock_client=bedrock_answer())
    assert report["candidate_source"] == "screening"
    assert report["market_data_date"] == "2026-12-10"
    assert sorted(report["analysed_tickers"]) == sorted(fallers)


def test_holiday_gap(patched):
    store = patched(market(date(2026, 11, 25), date(2026, 11, 23), ["TCS.NS"]))
    report = app.main({"as_of": "2026-11-25T07:30:00+05:30", "skip_bedrock": True}, store=store)
    assert report["drop_session_date"] == "2026-11-23"
    assert report["analysed_tickers"] == ["TCS.NS"]


def test_stale_data_fails_loudly_and_publishes_error(patched):
    # The production failure: at 07:30 on 11 Dec the data ends on 9 Dec, but
    # the 16:00 outlook already covered 10 Dec.
    yf = market(date(2026, 12, 9), date(2026, 12, 9), ["HEROMOTOCO.NS"])
    store = patched(yf, outlooks=[
        (date(2026, 12, 9), ["HEROMOTOCO.NS"]),
        (date(2026, 12, 10), ["RELIANCE.NS", "JSWSTEEL.NS"]),
    ])
    with pytest.raises(app.StaleSessionError) as err:
        app.main({"as_of": "2026-12-11T07:30:00+05:30"}, store=store, bedrock_client=bedrock_answer())
    assert "2026-12-10" in str(err.value)
    report = store.read_json("2026/12/11/stock_ai_report.json")
    assert report["status"] == "ERROR"
    assert report["ranked_candidates"] == []
    assert store.read_json("2026/12/11/stock_analysis_dataset.json") is None


def test_lambda_handler_reraises(patched, monkeypatch):
    def boom(*_args, **_kwargs):
        raise app.StaleSessionError("stale")
    monkeypatch.setattr(app, "main", boom)
    with pytest.raises(app.StaleSessionError):
        app.lambda_handler({}, None)


NOW = datetime(2026, 12, 15, 7, 30, tzinfo=IST)
GOOD = date(2026, 12, 14)
INDEX = trading_days(date(2026, 12, 1), date(2026, 12, 15))


def rows(day):
    return [{"ticker": "A.NS", "market_data_date": day.isoformat()}]


def test_guard_passes_when_everything_agrees():
    assert app.drop_session_problems(NOW, GOOD, INDEX, {"session_date": "2026-12-14"}, [],
                                     rows(GOOD), [INDEX]) == []


@pytest.mark.parametrize("kwargs, needle", [
    ({"previous_outlook": {"session_date": "2026-12-11"}}, "outlook session_date"),
    ({"newer_sessions": [date(2026, 12, 14)], "drop": date(2026, 12, 11)}, "newer session"),
    ({"index_dates": [d for d in INDEX if d < GOOD]}, "^NSEI latest"),
    ({"rows": rows(date(2026, 12, 11))}, "market_data_date"),
    ({"stock_dates": [[d for d in INDEX if d < GOOD]] * 3}, "Most stocks"),
])
def test_guard_flags_each_mismatch(kwargs, needle):
    drop = kwargs.get("drop", GOOD)
    index = kwargs.get("index_dates", INDEX if drop == GOOD else [d for d in INDEX if d <= drop])
    problems = app.drop_session_problems(
        NOW, drop, index,
        kwargs.get("previous_outlook"),
        kwargs.get("newer_sessions", []),
        kwargs.get("rows", rows(drop)),
        kwargs.get("stock_dates", [index]),
    )
    assert any(needle in p for p in problems), problems


def test_guard_rejects_old_session():
    problems = app.drop_session_problems(NOW, date(2026, 12, 4), INDEX, None, [], [], [])
    assert any("stale" in p for p in problems)
