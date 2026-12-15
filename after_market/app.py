import json
import math
import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import boto3
import numpy as np
import pandas as pd
import yfinance as yf
from botocore.config import Config


# ============================================================
# CONFIGURATION
# ============================================================

AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
S3_BUCKET = os.environ.get("S3_BUCKET", "saravanesh-stock-ai-results")
LOCAL_TIMEZONE = ZoneInfo("Asia/Kolkata")
PREDICTION_FILENAME = os.environ.get("PREDICTION_FILENAME", "stock_ai_report.json")
EVALUATION_FILENAME = os.environ.get("EVALUATION_FILENAME", "evaluation.json")
HISTORY_LOOKBACK_DAYS = max(7, int(os.environ.get("HISTORY_LOOKBACK_DAYS", "15")))
# Log when the morning report's drop-session close and Yahoo's differ by more than this.
REFERENCE_CLOSE_TOLERANCE_PERCENT = float(os.environ.get("REFERENCE_CLOSE_TOLERANCE_PERCENT", "0.1"))

AWS_CONFIG = Config(
    retries={"max_attempts": 3, "mode": "standard"},
    connect_timeout=5,
    read_timeout=30,
)
s3 = boto3.client("s3", region_name=AWS_REGION, config=AWS_CONFIG)

# yfinance may try to write timezone/cookie caches. Lambda's /tmp is writable.
try:
    yf.set_tz_cache_location("/tmp/yfinance")
except Exception as exc:
    print(f"Could not configure yfinance cache location: {exc}")


# ============================================================
# DATE / S3 HELPERS
# ============================================================

def now_ist():
    return datetime.now(LOCAL_TIMEZONE)


def get_evaluation_date():
    # The evaluator is scheduled after the NSE market close.
    return now_ist().date()


def date_prefix(value):
    return value.strftime("%Y/%m/%d")


def read_json_from_s3(key):
    print(f"Reading s3://{S3_BUCKET}/{key}")
    response = s3.get_object(Bucket=S3_BUCKET, Key=key)
    return json.loads(response["Body"].read().decode("utf-8"))


def upload_json_to_s3(payload, key):
    body = json.dumps(
        payload, indent=2, ensure_ascii=False, default=str, allow_nan=False
    )
    print(f"Uploading s3://{S3_BUCKET}/{key}")
    s3.put_object(
        Bucket=S3_BUCKET,
        Key=key,
        Body=body.encode("utf-8"),
        ContentType="application/json",
    )
    return f"s3://{S3_BUCKET}/{key}"


def safe_float(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


# ============================================================
# MARKET PRICE LOOKUP
# ============================================================

class NoSessionBarError(ValueError):
    """Yahoo has no completed bar for the evaluation date (holiday or not yet published)."""


def _normalise_index_date(index_value):
    ts = pd.Timestamp(index_value)
    if ts.tzinfo is not None:
        # Yahoo daily bars are exchange-local. Use the date component
        # represented by the returned timestamp.
        ts = ts.tz_localize(None)
    return ts.date()


def get_reference_and_actual_close(ticker, evaluation_date):
    """
    Fetch a window ending on evaluation_date and locate:
      - latest available close strictly before evaluation_date
      - close exactly on evaluation_date

    This avoids assuming the previous calendar day was a trading day.
    """
    start_date = evaluation_date - timedelta(days=HISTORY_LOOKBACK_DAYS)
    end_date = evaluation_date + timedelta(days=1)

    print(
        f"Downloading {ticker}: "
        f"{start_date.isoformat()} through {evaluation_date.isoformat()}"
    )

    history = yf.Ticker(ticker).history(
        start=start_date.isoformat(),
        end=end_date.isoformat(),
        interval="1d",
        auto_adjust=True,
        actions=False,
    )

    if history is None or history.empty or "Close" not in history.columns:
        raise ValueError("Yahoo Finance returned no daily closing-price data")

    closes = []
    for index_value, row in history.iterrows():
        close = safe_float(row.get("Close"))
        if close is None or close <= 0:
            continue
        bar_date = _normalise_index_date(index_value)
        closes.append((bar_date, close))

    closes.sort(key=lambda item: item[0])

    actual = next(
        ((bar_date, close) for bar_date, close in closes if bar_date == evaluation_date),
        None,
    )
    previous = [
        (bar_date, close)
        for bar_date, close in closes
        if bar_date < evaluation_date
    ]

    if actual is None:
        available_dates = [d.isoformat() for d, _ in closes[-5:]]
        raise NoSessionBarError(
            f"No completed price bar found for evaluation date "
            f"{evaluation_date.isoformat()}; recent returned dates={available_dates}"
        )

    if not previous:
        raise ValueError("No previous trading-session close found")

    reference_date, reference_close = previous[-1]
    actual_date, actual_close = actual

    return {
        "reference_date": reference_date,
        "reference_close": reference_close,
        "actual_date": actual_date,
        "actual_close": actual_close,
    }


# ============================================================
# PER-STOCK EVALUATION
# ============================================================

DIRECTIONS = ("UP", "DOWN", "FLAT")


def actual_direction_of(actual_return):
    if actual_return > 0:
        return "UP"
    if actual_return < 0:
        return "DOWN"
    return "FLAT"


def reference_close_from_report(candidate, yahoo_prices, drop_session):
    """(reference date, reference close, source, Yahoo difference %).

    The reference is the drop-session close the morning report analysed, taken
    from that report; Yahoo supplies only today's close. Older reports without
    drop_session_close fall back to Yahoo's previous close.
    """
    ticker = candidate.get("ticker") or "UNKNOWN"
    report_close = safe_float(candidate.get("drop_session_close"))
    yahoo_date = yahoo_prices["reference_date"]
    yahoo_close = yahoo_prices["reference_close"]
    if report_close is None or report_close <= 0 or not drop_session:
        return yahoo_date.isoformat(), yahoo_close, "yahoo", None
    drop_session = str(drop_session)[:10]
    difference = None
    if yahoo_date.isoformat() == drop_session and yahoo_close:
        difference = (yahoo_close - report_close) / report_close * 100
        if abs(difference) > REFERENCE_CLOSE_TOLERANCE_PERCENT:
            print(
                f"WARNING {ticker}: Yahoo's {drop_session} close {yahoo_close:.2f} differs from the "
                f"morning report's {report_close:.2f} by {difference:+.2f}%"
            )
    else:
        print(
            f"WARNING {ticker}: Yahoo's previous session is {yahoo_date.isoformat()}, "
            f"not the report's drop session {drop_session}; using the report's close"
        )
    return drop_session, report_close, "morning_report", difference


def evaluate_candidate(candidate, evaluation_date, report_drop_session=None, generated_after_open=False):
    ticker = candidate.get("ticker") or "UNKNOWN"
    company = candidate.get("company") or ticker
    # The report's own call. Never re-derived here: the morning Lambda sets it
    # from the expected move, and the UI shows the same field.
    predicted_direction = str(candidate.get("predicted_direction") or "").upper() or None
    drop_session = candidate.get("drop_session_date") or report_drop_session

    probability = safe_float(
        candidate.get("next_day_probability_positive_percent")
    )
    expected_move = safe_float(
        candidate.get("expected_next_day_move_percent")
    )
    range_low = safe_float(candidate.get("expected_range_low_percent"))
    range_high = safe_float(candidate.get("expected_range_high_percent"))

    result = {
        "ticker": ticker,
        "company": company,
        "status": "FAILED",
        "prediction_date": evaluation_date.isoformat(),
        "evaluation_date": evaluation_date.isoformat(),
        "positive_probability_percent": probability,
        "expected_move_percent": expected_move,
        "expected_range_low_percent": range_low,
        "expected_range_high_percent": range_high,
        "overall_score": candidate.get("overall_score"),
        "verdict": candidate.get("verdict"),
        "predicted_direction": predicted_direction,
        "probability_adjusted": bool(candidate.get("probability_adjusted")),
        "drop_session_date": drop_session,
    }
    if candidate.get("probability_adjusted"):
        result["original_probability_percent"] = safe_float(candidate.get("original_probability_percent"))

    if predicted_direction not in DIRECTIONS:
        result["error"] = "Missing or invalid predicted_direction in the prediction report"
        return result

    if probability is None or not 0 <= probability <= 100:
        result["error"] = "Missing or invalid next_day_probability_positive_percent"
        return result

    if expected_move is None:
        result["error"] = "Missing or invalid expected_next_day_move_percent"
        return result

    if range_low is None or range_high is None or range_low > range_high:
        result["error"] = "Missing or invalid expected range"
        return result

    try:
        prices = get_reference_and_actual_close(ticker, evaluation_date)
        reference_date, reference_close, reference_source, reference_difference = (
            reference_close_from_report(candidate, prices, drop_session)
        )
        actual_close = prices["actual_close"]

        actual_return = ((actual_close - reference_close) / reference_close) * 100

        actual_direction = actual_direction_of(actual_return)
        actual_outcome = 1.0 if actual_direction == "UP" else 0.0

        # A FLAT prediction is no call, and a flat close is neither up nor
        # down: keep direction_correct null rather than scoring either.
        direction_correct = (
            None if "FLAT" in (actual_direction, predicted_direction)
            else predicted_direction == actual_direction
        )
        yahoo_reference_date = prices["reference_date"].isoformat()
        # Did the morning report analyse the session right before today, before
        # the open? A run at or after 09:15 IST (a late manual re-run) never
        # counts as a fair prediction.
        if generated_after_open:
            timing_ok = False
        else:
            timing_ok = None if not drop_session else str(drop_session)[:10] == yahoo_reference_date

        move_error = actual_return - expected_move
        inside_range = range_low <= actual_return <= range_high
        brier_error = ((probability / 100.0) - actual_outcome) ** 2

        result.update({
            "status": "SUCCESS",
            "reference_date": reference_date,
            "timing_ok": timing_ok,
            "actual_date": prices["actual_date"].isoformat(),
            "reference_close": reference_close,
            "reference_source": reference_source,
            "yahoo_reference_date": yahoo_reference_date,
            "yahoo_reference_close": prices["reference_close"],
            "reference_close_difference_percent": reference_difference,
            "generated_after_open": bool(generated_after_open),
            "actual_close": actual_close,
            "actual_return_percent": actual_return,
            "actual_direction": actual_direction,
            "direction_correct": direction_correct,
            "expected_move_error_percent": move_error,
            "absolute_move_error_percent": abs(move_error),
            "inside_expected_range": inside_range,
            "probability_squared_error": brier_error,
        })

    except Exception as exc:
        result["error"] = str(exc)
        result["no_session_bar"] = isinstance(exc, NoSessionBarError)
        print(f"Evaluation failed for {ticker}: {exc}")

    return result


# ============================================================
# REPORT GENERATION
# ============================================================

def build_evaluation_report(prediction_report, evaluation_date, results, prediction_key):
    successful = [item for item in results if item.get("status") == "SUCCESS"]
    directional = [
        item for item in successful
        if item.get("direction_correct") is not None
    ]
    correct = sum(1 for item in directional if item["direction_correct"])
    timing_checked = [item for item in successful if isinstance(item.get("timing_ok"), bool)]
    incorrect = len(directional) - correct

    def average(values):
        return float(np.mean(values)) if values else None

    absolute_errors = [
        item["absolute_move_error_percent"] for item in successful
        if item.get("absolute_move_error_percent") is not None
    ]
    range_hits = [
        item for item in successful
        if isinstance(item.get("inside_expected_range"), bool)
    ]
    brier_scores = [
        item["probability_squared_error"] for item in successful
        if item.get("probability_squared_error") is not None
    ]

    return {
        "generated_at": now_ist().isoformat(),
        "timezone": "Asia/Kolkata",
        "prediction_date": evaluation_date.isoformat(),
        "evaluation_date": evaluation_date.isoformat(),
        "description": "Evaluation of same-day AI stock predictions against actual market results",
        "prediction_file": f"s3://{S3_BUCKET}/{prediction_key}",
        "model": prediction_report.get("model"),
        "screening_rule": prediction_report.get("screening_rule"),
        "stocks_requested": prediction_report.get("stocks_requested"),
        "stocks_selected_in_prediction": len(
            prediction_report.get("ranked_candidates", [])
        ),
        "stocks_evaluated": len(successful),
        "stocks_failed": len(results) - len(successful),
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "direction_accuracy_percent": (
            round(correct / len(directional) * 100, 2)
            if directional else None
        ),
        "average_absolute_move_error_percent": average(absolute_errors),
        "range_accuracy_percent": (
            round(
                sum(1 for item in range_hits if item["inside_expected_range"])
                / len(range_hits) * 100,
                2,
            )
            if range_hits else None
        ),
        "average_probability_squared_error": average(brier_scores),
        "no_call_predictions": sum(1 for item in successful if item.get("predicted_direction") == "FLAT"),
        "probabilities_adjusted": sum(1 for item in results if item.get("probability_adjusted")),
        "drop_session_date": prediction_report.get("drop_session_date"),
        "drop_session_source": prediction_report.get("drop_session_source"),
        "generated_after_open": bool(prediction_report.get("generated_after_open")),
        "timing_ok": (all(item["timing_ok"] for item in timing_checked) if timing_checked else None),
        "timing_mismatches": sum(1 for item in timing_checked if not item["timing_ok"]),
        "results": results,
    }


# ============================================================
# MAIN / LAMBDA HANDLER
# ============================================================

def main():
    evaluation_date = get_evaluation_date()
    prefix = date_prefix(evaluation_date)
    prediction_key = f"{prefix}/{PREDICTION_FILENAME}"
    evaluation_key = f"{prefix}/{EVALUATION_FILENAME}"

    print("=" * 60)
    print("STOCK-AI AFTER-MARKET EVALUATOR")
    print(f"Evaluation date (IST): {evaluation_date.isoformat()}")
    print(f"Prediction input: s3://{S3_BUCKET}/{prediction_key}")
    print("=" * 60)

    try:
        prediction_report = read_json_from_s3(prediction_key)
    except s3.exceptions.NoSuchKey:
        return {
            "status": "SKIPPED",
            "message": "Today's prediction report was not found; no evaluation generated.",
            "prediction_key": prediction_key,
        }
    except Exception as exc:
        # S3 commonly reports missing objects as ClientError/404 rather than
        # the generated NoSuchKey class. Detect that case without hiding others.
        response = getattr(exc, "response", {})
        error_code = response.get("Error", {}).get("Code")
        if error_code in ("NoSuchKey", "404", "NotFound"):
            return {
                "status": "SKIPPED",
                "message": "Today's prediction report was not found; no evaluation generated.",
                "prediction_key": prediction_key,
            }
        raise

    if prediction_report.get("status") == "ERROR":
        message = f"Morning report is an error report ({prediction_report.get('error')}); nothing to evaluate."
        print(f"SKIPPED: {message}")
        return {"status": "SKIPPED", "message": message, "prediction_key": prediction_key}

    candidates = prediction_report.get("ranked_candidates", [])
    if not isinstance(candidates, list):
        raise ValueError("Prediction report ranked_candidates must be a list")

    print(f"Stocks found in prediction report: {len(candidates)}")

    results = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            results.append({
                "ticker": "UNKNOWN",
                "status": "FAILED",
                "error": "Candidate record is not a JSON object",
            })
            continue
        ticker = candidate.get("ticker", "UNKNOWN")
        print(f"\nEvaluating {ticker}...")
        results.append(evaluate_candidate(
            candidate, evaluation_date, prediction_report.get("drop_session_date"),
            bool(prediction_report.get("generated_after_open")),
        ))

    # Every stock lacking today's bar means no session was evaluated, not that
    # every prediction failed. Don't write a misleading evaluation.json.
    if results and all(item.get("no_session_bar") for item in results):
        message = (
            f"No completed market session for {evaluation_date.isoformat()} "
            "(holiday, or Yahoo has not published today's close). No evaluation written."
        )
        print(f"SKIPPED: {message}")
        return {
            "status": "SKIPPED",
            "message": message,
            "evaluation_date": evaluation_date.isoformat(),
        }

    report = build_evaluation_report(
        prediction_report, evaluation_date, results, prediction_key
    )
    location = upload_json_to_s3(report, evaluation_key)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print(f"Evaluated successfully: {report['stocks_evaluated']}")
    print(f"Failed: {report['stocks_failed']}")
    print(f"Direction accuracy: {report['direction_accuracy_percent']}")
    print(f"Average absolute move error: {report['average_absolute_move_error_percent']}")
    print(f"Range accuracy: {report['range_accuracy_percent']}")
    print(f"Saved: {location}")
    print("=" * 60)

    return {
        "status": "COMPLETED",
        "evaluation_key": evaluation_key,
        "evaluation_location": location,
        "stocks_evaluated": report["stocks_evaluated"],
        "stocks_failed": report["stocks_failed"],
        "direction_accuracy_percent": report["direction_accuracy_percent"],
    }


def lambda_handler(event, context):
    request_id = getattr(context, "aws_request_id", "local-run") if context else "local-run"
    print(f"After-market Lambda started. Request ID: {request_id}")
    try:
        result = main()
        return {
            "statusCode": 200,
            "body": json.dumps(result, default=str),
        }
    except Exception as exc:
        print(f"FATAL EVALUATION ERROR: {exc}")
        return {
            "statusCode": 500,
            "body": json.dumps({
                "status": "FAILED",
                "error": str(exc),
            }),
        }


if __name__ == "__main__":
    print(json.dumps(lambda_handler({}, None), indent=2))
