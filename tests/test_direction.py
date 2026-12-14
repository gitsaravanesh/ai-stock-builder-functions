import pytest

from common import direction as d
from conftest import FakeBedrock, load_app

TOOL = {"toolSpec": {"name": "submit", "inputSchema": {"json": {"type": "object"}}}}
P, M = "next_day_probability_positive_percent", "expected_next_day_move_percent"


@pytest.mark.parametrize("p, move, expected_p, expected_dir, adjusted", [
    (55, -1.5, 45, "DOWN", True),    # the reported bug
    (55, -0.5, 45, "DOWN", True),
    (50, -0.5, 49, "DOWN", True),
    (45, 1.0, 55, "UP", True),
    (50, 0.2, 51, "UP", True),
    (60, 0, 50, "FLAT", True),
    (40, -1.0, 40, "DOWN", False),
    (62, 0.8, 62, "UP", False),
    (50, 0, 50, "FLAT", False),
    (55, -0.001, 50, "FLAT", True),  # rounds to 0.00%, as shown in the report
])
def test_apply_direction(p, move, expected_p, expected_dir, adjusted):
    result = d.apply_direction({P: p, M: move}, P, M)
    assert result[P] == expected_p
    assert result["predicted_direction"] == expected_dir
    assert result["probability_adjusted"] is adjusted
    if adjusted:
        assert result["original_probability_percent"] == p
    else:
        assert "original_probability_percent" not in result


def test_direction_ignores_model_supplied_direction():
    result = d.apply_direction({P: 55, M: -1.5, "predicted_direction": "UP"}, P, M)
    assert result["predicted_direction"] == "DOWN"


def test_invalid_values_raise():
    with pytest.raises(ValueError):
        d.apply_direction({P: None, M: 1}, P, M)
    with pytest.raises(ValueError):
        d.apply_direction({P: 50, M: "abc"}, P, M)


def test_retry_fixes_conflict_without_code_adjustment():
    bedrock = FakeBedrock({P: 55, M: -1.5}, {P: 42, M: -1.5})
    result = d.ask_consistent(bedrock, "m", "sys", "user", TOOL, 100, P, M, log=lambda *_: None)
    assert len(bedrock.requests) == 2
    retry_text = bedrock.requests[1]["messages"][0]["content"][0]["text"]
    assert "-1.5%" in retry_text and "55%" in retry_text
    assert result[P] == 42
    assert result["probability_adjusted"] is False
    assert result["consistency_retry"] is True
    assert result["predicted_direction"] == "DOWN"


def test_still_conflicting_after_retry_is_corrected_in_code():
    bedrock = FakeBedrock({P: 55, M: -1.5})
    result = d.ask_consistent(bedrock, "m", "sys", "user", TOOL, 100, P, M, log=lambda *_: None)
    assert len(bedrock.requests) == 2  # one retry only
    assert result[P] == 45
    assert result["original_probability_percent"] == 55
    assert result["probability_adjusted"] is True
    assert result["predicted_direction"] == "DOWN"


def test_consistent_answer_needs_no_retry_and_forces_the_tool():
    bedrock = FakeBedrock({P: 40, M: -0.6})
    result = d.ask_consistent(bedrock, "m", "sys", "user", TOOL, 100, P, M)
    assert len(bedrock.requests) == 1
    assert bedrock.requests[0]["toolConfig"]["toolChoice"] == {"tool": {"name": "submit"}}
    assert result["consistency_retry"] is False


def test_text_json_fallback():
    response = {"output": {"message": {"content": [{"text": '```json\n{"a": 1}\n```'}]}}}
    assert d.extract_tool_input(response, "submit") == {"a": 1}


def test_morning_lambda_55_percent_minus_1_5():
    app = load_app("before_market")
    bedrock = FakeBedrock({"overall_score": 55, P: 55, M: -1.5, "expected_range_low_percent": -4,
                           "expected_range_high_percent": 1, "verdict": "CANDIDATE"})
    record = {"ticker": "DRREDDY.NS", "company": "Dr. Reddy's", "drop_session_date": "2026-12-11",
              "market_snapshot": {"market_data_date": "2026-12-11", "change_percent": -3.47}}
    result = app.analyze_with_bedrock(record, bedrock)
    assert result[P] == 45
    assert result["probability_adjusted"] is True
    assert result["original_probability_percent"] == 55
    assert result["predicted_direction"] == "DOWN"
    assert result["drop_session_date"] == "2026-12-11"
    assert "Consistency rule" in bedrock.requests[0]["system"][0]["text"]


def test_outlook_lambda_derives_everything_from_move():
    app = load_app("next_trading_day")
    # INFY in the 14 Dec outlook: 50% with -0.12% was published as POSITIVE.
    bedrock = FakeBedrock({"probability_positive_percent": 50, M: -0.12,
                           "expected_range_low_percent": -1, "expected_range_high_percent": 1,
                           "reason": "r", "key_risk": "k"})
    outlook = app.analyze_with_bedrock({"ticker": "INFY.NS"}, bedrock)
    assert outlook["predicted_direction"] == "DOWN"
    assert outlook["will_increase"] is False
    assert outlook["verdict"] == "DECREASE"
    assert outlook["probability_positive_percent"] == 49
    assert outlook["probability_adjusted"] is True
    assert outlook["original_probability_percent"] == 50


def test_outlook_flat_move():
    app = load_app("next_trading_day")
    bedrock = FakeBedrock({"probability_positive_percent": 50, M: 0,
                           "expected_range_low_percent": -1, "expected_range_high_percent": 1,
                           "reason": "r", "key_risk": "k"})
    outlook = app.analyze_with_bedrock({"ticker": "X.NS"}, bedrock)
    assert outlook["predicted_direction"] == "FLAT"
    assert outlook["verdict"] == "FLAT"
    assert outlook["will_increase"] is False
