import json
from datetime import date, datetime

import pytest

from common.market_session import IST
from conftest import FakeBedrock, FakeYF, load_app, trading_days

app = load_app("before_market")

P, M = app.PROBABILITY_KEY, app.MOVE_KEY

# Real evening files: 2026/12/14 and 2026/12/11 next_trading_day_report.json
# (ticker, close, previous_close, change_percent), in drop_rank order.
EVENING_14 = [("HEROMOTOCO.NS", 5257.5, 5502.5, -4.45), ("TRENT.NS", 3164, 3225, -1.89),
              ("ITC.NS", 300.6, 305.5, -1.6), ("INFY.NS", 1189.2, 1204, -1.23),
              ("SBIN.NS", 1127.1, 1141, -1.22)]
EVENING_11 = [("DRREDDY.NS", 1367.8, 1417, -3.47), ("INFY.NS", 1204, 1228, -1.95),
              ("ADANIENT.NS", 2475.4, 2512.7, -1.48), ("HCLTECH.NS", 1536.1, 1556.5, -1.31),
              ("WIPRO.NS", 197.74, 200.03, -1.14)]
TICKERS_14 = [row[0] for row in EVENING_14]
TICKERS_11 = [row[0] for row in EVENING_11]
# The market-snapshot keys the model has always been given (snapshot_row).
SNAPSHOT_KEYS = ["ticker", "market_data_date", "drop_session_date", "previous_session_date",
                 "previous_close", "current_close", "change_percent", "change_percent_raw", "volume"]


def series_through(last_day, drops=None):
    """Flat 100 closes for every trading day up to last_day; drops = {date: close}."""
    out = {d: 100.0 for d in trading_days(date(2021, 1, 1), last_day)}
    out.update(drops or {})
    return out


def market(last_day, drop_day=None, fallers=()):
    """Yahoo as seen at the run: every Nifty 50 name and ^NSEI up to last_day."""
    series = {}
    for ticker in app.NIFTY_50 + ["^NSEI"]:
        drops = {drop_day: 98.0} if ticker in fallers else {}
        series[ticker] = series_through(last_day, drops)
    return FakeYF(series)


def evening_report(session_day, rows, previous_day=None, **extra):
    report = {
        "session_date": session_day.isoformat(),
        "stocks_eligible": len(rows),
        "stocks_with_session_bar": 50,
        "candidates": [
            {"ticker": t, "drop_rank": i + 1, "session_date": session_day.isoformat(),
             "previous_session_date": (previous_day or session_day).isoformat(),
             "close": close, "previous_close": prev, "change_percent": chg, "volume": 1000 + i}
            for i, (t, close, prev, chg) in enumerate(rows)
        ],
    }
    report.update(extra)
    return report


def synthetic(tickers):
    return [(t, 98.0, 100.0, -2.0) for t in tickers]


@pytest.fixture
def patched(monkeypatch, tmp_path):
    monkeypatch.setattr(app.time, "sleep", lambda *_: None)
    monkeypatch.setattr(app, "get_news", lambda *_: [])
    monkeypatch.setattr(app, "get_fundamentals", lambda *_: {})
    inputs = tmp_path / "in"

    def setup(yf, evenings=()):
        monkeypatch.setattr(app, "yf", yf)
        for report in evenings:
            path = inputs / report["session_date"].replace("-", "/") / "next_trading_day_report.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report))
        return app.LocalStore(inputs, tmp_path / "out")

    return setup


def bedrock_answer():
    return FakeBedrock({"overall_score": 55, P: 55, M: -1.5, "expected_range_low_percent": -4,
                        "expected_range_high_percent": 1, "verdict": "WATCH", "risk_score": 40,
                        "key_risk": "k", "reasoning": "r"})


def test_tuesday_uses_mondays_evening_file_while_yahoo_lags(patched):
    # Tue 15 Dec 07:30: Yahoo has nothing after Fri 11 Dec (the production failure).
    yf = market(date(2026, 12, 11))
    store = patched(yf, evenings=[
        evening_report(date(2026, 12, 11), EVENING_11, date(2026, 12, 10)),
        evening_report(date(2026, 12, 14), EVENING_14, date(2026, 12, 11)),
    ])
    report = app.main({"as_of": "2026-12-15T07:30:00+05:30"}, store=store, bedrock_client=bedrock_answer())

    assert report["status"] == "SUCCESS"
    assert report["drop_session_date"] == "2026-12-14"
    assert report["market_data_date"] == "2026-12-14"
    assert report["drop_session_source"] == "evening_file"
    assert report["candidate_source"] == "2026/12/14/next_trading_day_report.json"
    assert report["analysed_tickers"] == TICKERS_14
    assert report["yahoo_latest_session"] == "2026-12-11"
    assert report["yahoo_lagging"] is True
    assert report["generated_after_open"] is False
    assert report["history_without_drop_session_bar"] == TICKERS_14

    # Drop-session prices come from the evening file, in the snapshot's usual shape.
    dataset = store.read_json("2026/12/15/stock_analysis_dataset.json")
    hero = dataset[0]["market_snapshot"]
    assert list(hero) == SNAPSHOT_KEYS
    assert (hero["current_close"], hero["previous_close"], hero["change_percent"]) == (5257.5, 5502.5, -4.45)
    assert hero["previous_session_date"] == "2026-12-11"
    assert {r["market_snapshot"]["market_data_date"] for r in dataset} == {"2026-12-14"}

    closes = {row["ticker"]: row["drop_session_close"] for row in report["ranked_candidates"]}
    assert closes == {t: close for t, close, _, _ in EVENING_14}
    for row in report["ranked_candidates"]:
        assert row["predicted_direction"] == "DOWN"
        assert row[P] == 45 and row["probability_adjusted"] is True   # 55% / -1.5% corrected

    # History is downloaded only up to the drop session (exclusive end 15 Dec), never with period=.
    history_calls = [c for c in yf.calls if c["ticker"] != "^NSEI"]
    assert history_calls and {c["end"] for c in history_calls} == {"2026-12-15"}
    assert all(c["period"] is None for c in yf.calls)


def test_monday_skips_the_weekend(patched):
    store = patched(market(date(2026, 12, 11)), evenings=[
        evening_report(date(2026, 12, 11), EVENING_11, date(2026, 12, 10)),
    ])
    report = app.main({"as_of": "2026-12-14T07:30:00+05:30", "skip_bedrock": True}, store=store)
    assert report["status"] == "SUCCESS"
    assert report["drop_session_date"] == "2026-12-11"
    assert report["analysed_tickers"] == TICKERS_11
    assert report["yahoo_lagging"] is False


def test_day_after_holiday_uses_the_last_trading_day(patched):
    # 24 Nov 2026 is an NSE holiday: no evening file that day.
    store = patched(market(date(2026, 11, 23)), evenings=[
        evening_report(date(2026, 11, 23), synthetic(["TCS.NS"]), date(2026, 11, 20)),
    ])
    report = app.main({"as_of": "2026-11-25T07:30:00+05:30", "skip_bedrock": True}, store=store)
    assert report["drop_session_date"] == "2026-11-23"
    assert report["analysed_tickers"] == ["TCS.NS"]


def test_zero_candidates_is_a_valid_report_with_no_picks(patched):
    store = patched(market(date(2026, 12, 11)), evenings=[
        evening_report(date(2026, 12, 11), EVENING_11, date(2026, 12, 10)),
        evening_report(date(2026, 12, 14), [], date(2026, 12, 11), status="COMPLETED"),
    ])
    report = app.main({"as_of": "2026-12-15T07:30:00+05:30"}, store=store, bedrock_client=bedrock_answer())
    assert report["status"] == "SUCCESS"
    assert report["drop_session_date"] == "2026-12-14"
    assert report["stocks_selected"] == 0 and report["ranked_candidates"] == []
    assert "No Nifty 50 stock fell 1% or more on 2026-12-14" in report["message"]
    assert store.read_json("2026/12/15/stock_analysis_dataset.json") is None


def test_missing_evening_file_on_a_trading_day_is_held_back(patched):
    # Mon 14 Dec was a normal session but its 16:15 file is missing: never use Friday's stocks.
    store = patched(market(date(2026, 12, 11)), evenings=[
        evening_report(date(2026, 12, 11), EVENING_11, date(2026, 12, 10)),
    ])
    with pytest.raises(app.StaleSessionError) as err:
        app.main({"as_of": "2026-12-15T07:30:00+05:30"}, store=store, bedrock_client=bedrock_answer())
    assert "2026/12/14/next_trading_day_report.json" in str(err.value)
    report = store.read_json("2026/12/15/stock_ai_report.json")
    assert report["status"] == "ERROR"
    assert report["ranked_candidates"] == []
    assert report["missing_file"] == "2026/12/14/next_trading_day_report.json"
    assert report["drop_session_date"] == "2026-12-14"
    assert store.read_json("2026/12/15/stock_analysis_dataset.json") is None


def test_run_after_the_open_is_flagged(patched, monkeypatch):
    store = patched(market(date(2026, 12, 14)), evenings=[
        evening_report(date(2026, 12, 14), EVENING_14, date(2026, 12, 11)),
    ])
    report = app.main({"as_of": "2026-12-15T10:00:00+05:30", "skip_bedrock": True}, store=store)
    assert report["generated_after_open"] is True
    assert report["yahoo_lagging"] is False
    assert report["drop_session_date"] == "2026-12-14"

    # The evaluation never counts it as a fair prediction.
    after = load_app("after_market")
    row = {"ticker": "HEROMOTOCO.NS", "predicted_direction": "DOWN", "drop_session_date": "2026-12-14",
           "next_day_probability_positive_percent": 45, "expected_next_day_move_percent": -1.5,
           "expected_range_low_percent": -4, "expected_range_high_percent": 1, "drop_session_close": 5257.5}
    monkeypatch.setattr(after, "get_reference_and_actual_close", lambda *_: {
        "reference_date": date(2026, 12, 14), "reference_close": 5257.5,
        "actual_date": date(2026, 12, 15), "actual_close": 5200.0})
    result = after.evaluate_candidate(row, date(2026, 12, 15), report["drop_session_date"],
                                      report["generated_after_open"])
    assert result["timing_ok"] is False


def test_falls_back_to_yahoo_screening_without_any_evening_file(patched):
    fallers = ["RELIANCE.NS", "WIPRO.NS"]
    store = patched(market(date(2026, 12, 11), date(2026, 12, 10), fallers))
    report = app.main({"as_of": "2026-12-11T07:30:00+05:30"}, store=store, bedrock_client=bedrock_answer())
    assert report["drop_session_source"] == "yahoo_fallback"
    assert report["candidate_source"] == "screening"
    assert report["market_data_date"] == "2026-12-10"
    assert sorted(report["analysed_tickers"]) == sorted(fallers)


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
