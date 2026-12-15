from datetime import date

import pytest

from conftest import load_app

app = load_app("after_market")
EVAL_DAY = date(2026, 12, 15)


@pytest.fixture
def prices(monkeypatch):
    def setup(reference_close, actual_close, reference_date=date(2026, 12, 14)):
        monkeypatch.setattr(app, "get_reference_and_actual_close", lambda *_: {
            "reference_date": reference_date, "reference_close": reference_close,
            "actual_date": EVAL_DAY, "actual_close": actual_close,
        })
    return setup


def candidate(**overrides):
    row = {
        "ticker": "X.NS", "company": "X",
        "next_day_probability_positive_percent": 45, "expected_next_day_move_percent": -1.5,
        "expected_range_low_percent": -4, "expected_range_high_percent": 1,
        "predicted_direction": "DOWN", "drop_session_date": "2026-12-14",
    }
    row.update(overrides)
    return row


def test_reads_predicted_direction_from_report(prices):
    prices(100, 99)
    result = app.evaluate_candidate(candidate(), EVAL_DAY)
    assert result["predicted_direction"] == "DOWN"
    assert result["actual_direction"] == "DOWN"
    assert result["direction_correct"] is True
    assert result["timing_ok"] is True


def test_does_not_rederive_direction(prices):
    # If the report says UP, the evaluation scores UP even with a negative move.
    prices(100, 99)
    result = app.evaluate_candidate(candidate(predicted_direction="UP"), EVAL_DAY)
    assert result["direction_correct"] is False


def test_missing_predicted_direction_is_an_error(prices):
    prices(100, 99)
    row = candidate()
    del row["predicted_direction"]
    result = app.evaluate_candidate(row, EVAL_DAY)
    assert result["status"] == "FAILED"
    assert "predicted_direction" in result["error"]


def test_flat_prediction_is_no_call(prices):
    prices(100, 101)
    result = app.evaluate_candidate(candidate(predicted_direction="FLAT"), EVAL_DAY)
    assert result["direction_correct"] is None


def test_timing_mismatch(prices):
    prices(100, 101, reference_date=date(2026, 12, 14))
    result = app.evaluate_candidate(candidate(drop_session_date="2026-12-11"), EVAL_DAY)
    assert result["timing_ok"] is False


def test_timing_uses_report_level_session_and_null_when_unknown(prices):
    prices(100, 101)
    row = candidate()
    del row["drop_session_date"]
    assert app.evaluate_candidate(row, EVAL_DAY, "2026-12-14")["timing_ok"] is True
    assert app.evaluate_candidate(row, EVAL_DAY)["timing_ok"] is None


def test_report_summarises_timing_and_adjustments(prices):
    prices(100, 99)
    results = [
        app.evaluate_candidate(candidate(probability_adjusted=True, original_probability_percent=55), EVAL_DAY),
        app.evaluate_candidate(candidate(drop_session_date="2026-12-11"), EVAL_DAY),
    ]
    report = app.build_evaluation_report({"drop_session_date": "2026-12-14"}, EVAL_DAY, results, "k")
    assert report["timing_ok"] is False
    assert report["timing_mismatches"] == 1
    assert report["probabilities_adjusted"] == 1
    assert results[0]["original_probability_percent"] == 55


def test_reference_close_comes_from_morning_report(prices, capsys):
    # Yahoo's 14 Dec close (199) differs from the close the morning report
    # analysed (200) by 0.5%: measure from the report's close and log it.
    prices(199, 202)
    result = app.evaluate_candidate(candidate(drop_session_close=200), EVAL_DAY)
    assert result["reference_source"] == "morning_report"
    assert result["reference_close"] == 200
    assert result["reference_date"] == "2026-12-14"
    assert result["actual_return_percent"] == pytest.approx(1.0)
    assert result["yahoo_reference_close"] == 199
    assert result["reference_close_difference_percent"] == pytest.approx(-0.5)
    assert "differs from the morning report's 200.00 by -0.50%" in capsys.readouterr().out


def test_small_reference_difference_is_not_logged(prices, capsys):
    prices(200.1, 202)
    result = app.evaluate_candidate(candidate(drop_session_close=200), EVAL_DAY)
    assert result["reference_close"] == 200
    assert "WARNING" not in capsys.readouterr().out


def test_old_reports_without_drop_session_close_use_yahoo(prices):
    prices(100, 99)
    result = app.evaluate_candidate(candidate(), EVAL_DAY)
    assert result["reference_source"] == "yahoo"
    assert result["reference_close"] == 100


def test_report_generated_after_open_never_has_timing_ok(prices):
    # A 10:00 IST re-run analysed the right session, but after the open.
    prices(100, 99)
    result = app.evaluate_candidate(candidate(drop_session_close=100), EVAL_DAY, generated_after_open=True)
    assert result["timing_ok"] is False
    assert result["generated_after_open"] is True
    report = app.build_evaluation_report(
        {"drop_session_date": "2026-12-14", "generated_after_open": True}, EVAL_DAY, [result], "k")
    assert report["timing_ok"] is False
    assert report["generated_after_open"] is True
