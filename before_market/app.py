import argparse
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

# yfinance, pandas, numpy, ta, requests, feedparser and boto3 are imported
# lazily (see get_yf / aws_client and the functions that use them). Importing
# them at module scope pushed stock-function's init past Lambda's 10 s limit
# ("INIT_REPORT ... Status: timeout").
from common import direction as consistency
from common import drop_session as evening
from common.market_session import (
    IST,
    date_prefix,
    download_daily,
    ist_now,
    latest_completed_index_session,
    latest_completed_session,
    bar_dates,
    parse_date,
    session_move,
    sessions_with_quorum,
)

yf = None  # the yfinance module once loaded; tests replace it with a fake


def get_yf():
    global yf
    if yf is None:
        import yfinance

        # Lambda's filesystem is read-only except /tmp; the yfinance cache cannot
        # write under /home/sbx_user1051.
        try:
            yfinance.set_tz_cache_location("/tmp/yfinance")
        except Exception as exc:
            print(f"Could not configure yfinance cache location: {exc}")
        yf = yfinance
    return yf

# ============================ CONFIGURATION ============================
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET = os.getenv("S3_BUCKET", "saravanesh-stock-ai-results")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.amazon.nova-2-lite-v1:0")
# A 1% decline means change_percent <= -1.00. Override via Lambda env var if needed.
DROP_THRESHOLD = float(os.getenv("DROP_THRESHOLD", "-1.0"))
MAX_STOCKS = max(1, int(os.getenv("MAX_STOCKS", "5")))
HISTORY_YEARS = max(1, int(os.getenv("HISTORY_YEARS", "5")))
MAX_NEWS = max(1, int(os.getenv("MAX_NEWS", "10")))
HTTP_TIMEOUT_SECONDS = int(os.getenv("HTTP_TIMEOUT_SECONDS", "15"))
BEDROCK_MAX_TOKENS = int(os.getenv("BEDROCK_MAX_TOKENS", "4000"))
# Yahoo fallback only: the drop session can be at most this many calendar days
# old. Longer means the price data is stale, not that NSE was shut.
MAX_SESSION_GAP_DAYS = int(os.getenv("MAX_SESSION_GAP_DAYS", "6"))
LOCAL_TIMEZONE = IST
# A run starting at or after the NSE open is not a fair pre-market prediction.
MARKET_OPEN = datetime.strptime("09:15", "%H:%M").time()
NEXT_DAY_REPORT_FILENAME = evening.EVENING_FILENAME
REPORT_FILENAME = "stock_ai_report.json"
DATASET_FILENAME = "stock_analysis_dataset.json"
GOOGLE_NEWS_URL = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
PROBABILITY_KEY = "next_day_probability_positive_percent"
MOVE_KEY = "expected_next_day_move_percent"

# ============================ NIFTY 50 UNIVERSE ============================
NIFTY_50 = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS",
    "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
    "BEL.NS", "BHARTIARTL.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "ETERNAL.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS",
    "HDFCLIFE.NS", "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS",
    "ICICIBANK.NS", "INDUSINDBK.NS", "INFY.NS", "ITC.NS", "JIOFIN.NS",
    "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS", "M&M.NS", "MARUTI.NS",
    "MAXHEALTH.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS", "POWERGRID.NS",
    "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS", "SUNPHARMA.NS",
    "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "TCS.NS", "TECHM.NS",
    "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS"
]

# ============================ AWS CLIENTS ============================
_clients = {}


def aws_client(service):
    """boto3 client, created on first use (not at import) to keep Lambda init short."""
    if service not in _clients:
        import boto3
        from botocore.config import Config

        config = Config(retries={"max_attempts": 3, "mode": "standard"}, connect_timeout=5, read_timeout=30)
        _clients[service] = boto3.client(service, region_name=AWS_REGION, config=config)
    return _clients[service]

# ============================ GENERAL HELPERS ============================
def clean_number(value):
    import numpy as np
    import pandas as pd

    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (float,)):
        return value if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def dataframe_to_records(df):
    if df is None or df.empty:
        return []
    records = []
    for index, row in df.iterrows():
        date_value = index.date().isoformat() if hasattr(index, "date") else str(index)
        record = {"date": date_value}
        for column in df.columns:
            record[str(column)] = clean_number(row[column])
        records.append(record)
    return records


def json_dumps(data):
    return json.dumps(data, indent=2, ensure_ascii=False, default=str, allow_nan=False)

# ============================ STORAGE ============================
class S3Store:
    """Reads and writes report JSON in the results bucket."""

    def read_json(self, key):
        """The object at ``key``, or None when it does not exist."""
        try:
            response = aws_client("s3").get_object(Bucket=S3_BUCKET, Key=key)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in ("NoSuchKey", "404", "NotFound"):
                return None
            raise
        return json.loads(response["Body"].read().decode("utf-8"))

    def write_json(self, data, key):
        print(f"Uploading to s3://{S3_BUCKET}/{key}")
        aws_client("s3").put_object(
            Bucket=S3_BUCKET,
            Key=key,
            Body=json_dumps(data).encode("utf-8"),
            ContentType="application/json",
        )
        return f"s3://{S3_BUCKET}/{key}"


class LocalStore:
    """Dry run: reads from and writes to local folders laid out like the bucket. Never touches S3."""

    def __init__(self, input_dir, output_dir):
        self.input_dir = Path(input_dir) if input_dir else None
        self.output_dir = Path(output_dir)

    def read_json(self, key):
        for root in (self.output_dir, self.input_dir):
            if root and (root / key).is_file():
                return json.loads((root / key).read_text(encoding="utf-8"))
        return None

    def write_json(self, data, key):
        path = self.output_dir / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json_dumps(data), encoding="utf-8")
        print(f"Dry run: wrote {path}")
        return str(path)

# ============================ DROP SESSION ============================
class StaleSessionError(RuntimeError):
    """The morning run would analyse the wrong session. Nothing is published."""


def newer_outlook_sessions(store, drop_session, today):
    """Sessions after ``drop_session`` that a 16:00 outlook already covered. Any means our data is stale."""
    found = []
    day = drop_session + timedelta(days=1)
    while day < today:
        report = store.read_json(f"{date_prefix(day)}/{NEXT_DAY_REPORT_FILENAME}")
        session = parse_date((report or {}).get("session_date"))
        if session and session > drop_session:
            found.append(session)
        day += timedelta(days=1)
    return found


def drop_session_problems(now, drop_session, index_dates, previous_outlook, newer_sessions,
                          rows, stock_bar_dates, expected_tickers=None):
    """Every reason the drop session is not the previous completed session. Empty means OK."""
    today = now.date()
    problems = []
    if drop_session is None:
        return [f"No completed ^NSEI session before {today.isoformat()}"]
    if drop_session >= today:
        problems.append(f"Drop session {drop_session} is not before today {today}")
    if (today - drop_session).days > MAX_SESSION_GAP_DAYS:
        problems.append(
            f"Drop session {drop_session} is {(today - drop_session).days} days old; price data looks stale"
        )
    index_session = latest_completed_session(index_dates, now)
    if index_session != drop_session:
        problems.append(f"^NSEI latest completed session is {index_session}, not {drop_session}")
    if previous_outlook is not None:
        outlook_session = parse_date(previous_outlook.get("session_date"))
        if outlook_session != drop_session:
            problems.append(
                f"Previous evening's outlook session_date is {outlook_session}, not {drop_session}"
            )
    if newer_sessions:
        problems.append(
            "The 16:00 outlook already covered newer session(s) "
            + ", ".join(sorted(d.isoformat() for d in newer_sessions))
            + f"; drop session {drop_session} is stale"
        )
    if stock_bar_dates:
        quorum = max(1, (len(stock_bar_dates) + 1) // 2)
        stock_session = latest_completed_session(sessions_with_quorum(stock_bar_dates, quorum), now)
        if stock_session != drop_session:
            problems.append(f"Most stocks' latest completed session is {stock_session}, not {drop_session}")
    wrong = sorted({row.get("market_data_date") for row in rows} - {drop_session.isoformat()})
    if wrong:
        problems.append(f"Dataset market_data_date values {wrong} differ from drop session {drop_session}")
    if expected_tickers and not rows:
        problems.append(f"None of the outlook's stocks {expected_tickers} has a bar for {drop_session}")
    return problems


def snapshot_row(ticker, move):
    return {
        "ticker": ticker,
        "market_data_date": move["session_date"],
        "drop_session_date": move["session_date"],
        "previous_session_date": move["previous_session_date"],
        "previous_close": move["previous_close"],
        "current_close": move["close"],
        "change_percent": move["change_percent"],
        "change_percent_raw": move["change_percent_raw"],
        "volume": move["volume"],
    }

# ============================ MARKET DATA ============================
def get_market_snapshot(tickers, drop_session, today):
    """Each ticker's move on exactly ``drop_session``, downloaded through today (IST)."""
    print(f"\n[1] Downloading market data for {len(tickers)} tickers (drop session {drop_session})...")
    snapshot, failed, all_dates = [], [], []
    for ticker in tickers:
        try:
            history = download_daily(ticker, today, yf_module=get_yf())
            all_dates.append(bar_dates(history))
            move = session_move(history, drop_session)
            if move is None:
                print(f"Skipping {ticker}: no bar for {drop_session.isoformat()}")
                failed.append(ticker)
                continue
            snapshot.append(snapshot_row(ticker, move))
            print(f"{ticker:20} {move['change_percent']:7.2f}% ({move['session_date']})")
        except Exception as exc:
            print(f"ERROR downloading {ticker}: {exc}")
            failed.append(ticker)
    print(f"Market scan complete: {len(snapshot)} valid; {len(failed)} failed/skipped")
    if failed:
        print("Failed/skipped: " + ", ".join(failed))
    return snapshot, failed, all_dates

# ============================ SCREENING ============================
def select_candidates(snapshot):
    print("\n[2] Screening stocks...")
    candidates = [
        item for item in snapshot
        if isinstance(item.get("change_percent"), (int, float))
        and item.get("change_percent_raw", item["change_percent"]) <= DROP_THRESHOLD
    ]
    candidates.sort(key=lambda item: item.get("change_percent_raw", item["change_percent"]))  # largest decline first
    selected = candidates[:MAX_STOCKS]
    print(f"Threshold: <= {DROP_THRESHOLD:.2f}%; eligible: {len(candidates)}; selected: {len(selected)}")
    for item in selected:
        print(f"{item['ticker']:20} {item['change_percent']:7.2f}%")
    return selected, len(candidates)


def outlook_tickers(previous_outlook):
    rows = previous_outlook.get("candidates") or []
    rows = sorted(
        (row for row in rows if isinstance(row, dict) and row.get("ticker")),
        key=lambda row: row.get("drop_rank") or 999,
    )
    return [row["ticker"] for row in rows]


def evening_snapshot(outlook, drop_session):
    """Market-snapshot rows for the evening file's stocks, with that evening's
    drop-session prices. Same keys and order as snapshot_row, so the stock
    record sent to the model has the same shape as before.

    Returns (rows, tickers without usable prices).
    """
    rows, unusable = [], []
    candidates = sorted(
        (row for row in outlook.get("candidates") or [] if isinstance(row, dict) and row.get("ticker")),
        key=lambda row: row.get("drop_rank") or 999,
    )
    for row in candidates:
        try:
            close = float(row["close"])
            previous_close = float(row["previous_close"])
        except (KeyError, TypeError, ValueError):
            close = previous_close = None
        if not close or not previous_close or close <= 0 or previous_close <= 0:
            print(f"Skipping {row['ticker']}: evening file has no close/previous_close")
            unusable.append(row["ticker"])
            continue
        change_raw = ((close - previous_close) / previous_close) * 100
        change = row.get("change_percent")
        rows.append({
            "ticker": row["ticker"],
            "market_data_date": drop_session.isoformat(),
            "drop_session_date": drop_session.isoformat(),
            "previous_session_date": row.get("previous_session_date"),
            "previous_close": round(previous_close, 2),
            "current_close": round(close, 2),
            "change_percent": change if isinstance(change, (int, float)) else round(change_raw, 2),
            "change_percent_raw": change_raw,
            "volume": row.get("volume"),
        })
        print(f"{row['ticker']:20} {rows[-1]['change_percent']:7.2f}% ({drop_session}, evening file)")
    return rows, unusable

# ============================ COMPANY NAME ============================
def get_company_name(ticker):
    try:
        info = get_yf().Ticker(ticker).info
        name = info.get("longName") or info.get("shortName")
        if name:
            return str(name)
    except Exception as exc:
        print(f"Company name lookup failed for {ticker}: {exc}")
    return ticker.removesuffix(".NS")

# ============================ HISTORICAL ANALYSIS ============================
def get_historical_analysis(ticker, drop_session):
    """History up to and including the drop session (explicit IST range, no period=)."""
    import numpy as np
    import pandas as pd
    from ta.momentum import RSIIndicator
    from ta.trend import SMAIndicator, MACD

    print(f"\n[3] Historical analysis: {ticker}")
    try:
        history = download_daily(ticker, drop_session, lookback_days=365 * HISTORY_YEARS + 2, yf_module=get_yf())
    except Exception as exc:
        print(f"Historical download failed for {ticker}: {exc}")
        return {"error": f"Historical data download failed: {exc}"}
    if history is None or history.empty:
        return {"error": "No historical data available"}
    history = history.dropna(subset=["Close"]).copy()
    if history.empty:
        return {"error": "No valid closing-price history available"}

    history["Return"] = history["Close"].pct_change() * 100
    history["SMA20"] = SMAIndicator(history["Close"], window=20).sma_indicator()
    history["SMA50"] = SMAIndicator(history["Close"], window=50).sma_indicator()
    history["RSI"] = RSIIndicator(history["Close"], window=14).rsi()
    macd = MACD(history["Close"])
    history["MACD"] = macd.macd()
    history["MACD_signal"] = macd.macd_signal()

    # Use the same -1% threshold for historical analogues. Require five future
    # sessions so every event has comparable 1-, 3-, and 5-session returns.
    similar_events = []
    for i in range(max(0, len(history) - 5)):
        day_return = history["Return"].iloc[i]
        if pd.isna(day_return) or float(day_return) > DROP_THRESHOLD:
            continue
        start_price = float(history["Close"].iloc[i])
        if start_price <= 0:
            continue
        future = {}
        for horizon in (1, 3, 5):
            price = float(history["Close"].iloc[i + horizon])
            future[horizon] = ((price - start_price) / start_price) * 100
        similar_events.append({
            "date": history.index[i].date().isoformat(),
            "drop_percent": round(float(day_return), 2),
            "next_day_return": round(future[1], 2),
            "three_day_return": round(future[3], 2),
            "five_day_return": round(future[5], 2),
        })

    if similar_events:
        recovery_rate = 100 * sum(x["five_day_return"] > 0 for x in similar_events) / len(similar_events)
        average_next_day = float(np.mean([x["next_day_return"] for x in similar_events]))
        average_five_day = float(np.mean([x["five_day_return"] for x in similar_events]))
    else:
        recovery_rate = average_next_day = average_five_day = None

    latest = history.iloc[-1]
    columns = ["Open", "High", "Low", "Close", "Volume", "Return", "SMA20", "SMA50", "RSI", "MACD", "MACD_signal"]
    return {
        "latest": {
            "date": history.index[-1].date().isoformat(),
            "close": clean_number(latest.get("Close")),
            "volume": clean_number(latest.get("Volume")),
            "rsi": clean_number(latest.get("RSI")),
            "sma20": clean_number(latest.get("SMA20")),
            "sma50": clean_number(latest.get("SMA50")),
            "macd": clean_number(latest.get("MACD")),
            "macd_signal": clean_number(latest.get("MACD_signal")),
        },
        "historical_statistics": {
            "similar_drop_events": len(similar_events),
            "historical_recovery_rate_percent": clean_number(recovery_rate),
            "average_next_day_return_percent": clean_number(average_next_day),
            "average_five_day_return_percent": clean_number(average_five_day),
        },
        "similar_drop_events": similar_events[-20:],
        "recent_history": dataframe_to_records(history.tail(30)[columns]),
    }

# ============================ NEWS ============================
def get_news(ticker, company_name):
    import feedparser
    import requests

    print(f"\n[4] News search: {company_name}")
    url = GOOGLE_NEWS_URL.format(query=quote(f'"{company_name}" stock OR shares'))
    try:
        response = requests.get(
            url, timeout=HTTP_TIMEOUT_SECONDS,
            headers={"User-Agent": "Mozilla/5.0 StockAIResearch/1.0"},
        )
        response.raise_for_status()
        feed = feedparser.parse(response.content)
        cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        articles = []
        for entry in feed.entries:
            if len(articles) >= MAX_NEWS:
                break
            published = entry.get("published_parsed")
            published_iso = None
            if published:
                published_dt = datetime(*published[:6], tzinfo=timezone.utc)
                if published_dt < cutoff:
                    continue
                published_iso = published_dt.isoformat()
            source = entry.get("source")
            articles.append({
                "title": entry.get("title"),
                "summary": entry.get("summary"),
                "url": entry.get("link"),
                "published": published_iso,
                "source": source.get("title") if isinstance(source, dict) else None,
            })
        print(f"Found {len(articles)} recent news articles")
        return articles
    except Exception as exc:
        print(f"News error for {ticker}: {exc}")
        return []

# ============================ FUNDAMENTALS ============================
def get_fundamentals(ticker):
    print(f"\n[5] Fundamentals: {ticker}")
    fields = [
        "longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE",
        "priceToBook", "returnOnEquity", "profitMargins", "operatingMargins",
        "revenueGrowth", "earningsGrowth", "debtToEquity", "currentRatio",
        "freeCashflow", "operatingCashflow", "totalRevenue", "totalDebt", "totalCash",
        "recommendationKey", "numberOfAnalystOpinions",
    ]
    try:
        info = get_yf().Ticker(ticker).info
        return {field: clean_number(info.get(field)) for field in fields}
    except Exception as exc:
        print(f"Fundamental error for {ticker}: {exc}")
        return {"error": str(exc)}

# ============================ BUILD STOCK DATASET ============================
def build_stock_record(candidate, now, drop_session):
    ticker = candidate["ticker"]
    company = get_company_name(ticker)
    print("\n" + "=" * 38 + f"\nAnalyzing {company} ({ticker})\n" + "=" * 38)
    return {
        "analysis_timestamp": now.isoformat(),
        "ticker": ticker,
        "company": company,
        "drop_session_date": drop_session.isoformat(),
        "market_snapshot": candidate,
        "historical": get_historical_analysis(ticker, drop_session),
        "news": get_news(ticker, company),
        "fundamentals": get_fundamentals(ticker),
    }

# ============================ BEDROCK ============================
REPORT_TOOL = {
    "toolSpec": {
        "name": "submit_stock_analysis",
        "description": "Submit the recovery analysis for one stock.",
        "inputSchema": {"json": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "company": {"type": "string"},
                "overall_score": {"type": "number", "description": "0 extremely bearish, 50 neutral, 100 extremely bullish"},
                PROBABILITY_KEY: {"type": "number", "description": "Chance (0-100) that the next session close is above the drop-session close. Must agree with the expected move: below 50 if the move is negative, above 50 if positive, 50 if zero."},
                MOVE_KEY: {"type": "number", "description": "Expected percentage move from the drop-session close to the next session close."},
                "expected_range_low_percent": {"type": "number"},
                "expected_range_high_percent": {"type": "number"},
                "news_score": {"type": "number"},
                "technical_score": {"type": "number"},
                "historical_score": {"type": "number"},
                "fundamental_score": {"type": "number"},
                "risk_score": {"type": "number", "description": "0 lower risk, 100 very high risk"},
                "news_assessment": {"type": "string"},
                "historical_assessment": {"type": "string"},
                "technical_assessment": {"type": "string"},
                "fundamental_assessment": {"type": "string"},
                "bullish_factors": {"type": "array", "items": {"type": "string"}},
                "bearish_factors": {"type": "array", "items": {"type": "string"}},
                "key_catalyst": {"type": "string"},
                "key_risk": {"type": "string"},
                "verdict": {"type": "string", "enum": ["STRONG_CANDIDATE", "CANDIDATE", "WATCH", "AVOID"]},
                "reasoning": {"type": "string"},
            },
            "required": [
                "ticker", "company", "overall_score", PROBABILITY_KEY, MOVE_KEY,
                "expected_range_low_percent", "expected_range_high_percent", "risk_score",
                "key_risk", "verdict", "reasoning",
            ],
        }},
    }
}

SYSTEM_PROMPT = f"""
You are an equity research analysis agent, not a market oracle. Use only supplied evidence;
do not invent news, prices, financial figures, or facts. Estimate the probability that the next
trading session's close is above the drop session's close, the expected next-session percentage
move, and setup quality/risk. Consider recent price movement, historical behaviour after similar
declines, technicals, volume, news, fundamentals, catalysts and risks. Be conservative; oversold
alone does not mean a stock must recover. Answer by calling the submit_stock_analysis tool.

{consistency.CONSISTENCY_RULE}
"""


def analyze_with_bedrock(stock_record, bedrock_client=None):
    ticker = stock_record["ticker"]
    print(f"\n[6] Sending {ticker} to Amazon Bedrock...")
    user_prompt = f"""
Analyze this stock using ONLY the supplied data:
{json_dumps(stock_record)}
The drop session is {stock_record.get('drop_session_date')}. "Next session" means the next NSE
session after it, which is today's session.
overall_score: 0=extremely bearish, 50=neutral, 100=extremely bullish.
{PROBABILITY_KEY} is the chance the next session's close is above the drop session's close.
{MOVE_KEY} is the estimated percentage move from the drop session's close.
expected_range_low_percent must be <= expected_range_high_percent.
risk_score: 0=lower risk, 100=very high risk.
Do not give probability 90%+ unless evidence is exceptionally strong. This is experimental
research, not financial advice.
"""
    try:
        result = consistency.ask_consistent(
            bedrock_client or aws_client("bedrock-runtime"), BEDROCK_MODEL_ID, SYSTEM_PROMPT, user_prompt, REPORT_TOOL,
            BEDROCK_MAX_TOKENS, PROBABILITY_KEY, MOVE_KEY,
        )
        result.setdefault("ticker", ticker)
        result.setdefault("company", stock_record.get("company", ticker))
        result["ticker"] = ticker  # never let the model rename the stock
        snapshot = stock_record.get("market_snapshot") or {}
        result["drop_session_date"] = stock_record.get("drop_session_date")
        result["market_data_date"] = snapshot.get("market_data_date")
        result["change_percent"] = snapshot.get("change_percent")
        # The 16:00 evaluation measures from this close (not Yahoo's).
        result["drop_session_close"] = snapshot.get("current_close")
        result["previous_close"] = snapshot.get("previous_close")
        return result
    except Exception as exc:
        print(f"Bedrock error for {ticker}: {exc}")
        return {"ticker": ticker, "company": stock_record.get("company", ticker), "error": str(exc)}

# ============================ FINAL REPORT ============================
def report_header(now, drop_session, source, stocks_scanned, stocks_eligible, run_info):
    header = {
        "status": "SUCCESS",
        "generated_at": now.isoformat(),
        "timezone": "Asia/Kolkata",
        "description": "AI-generated stock recovery analysis",
        "screening_rule": f"Stocks with daily decline <= {DROP_THRESHOLD:.2f}%",
        "drop_session_date": drop_session.isoformat(),
        "market_data_date": drop_session.isoformat(),
        "candidate_source": source,
        "stocks_scanned": stocks_scanned,
        "stocks_eligible": stocks_eligible,
        "stocks_requested": MAX_STOCKS,
        "model": BEDROCK_MODEL_ID,
        "warning": "Experimental research model. Not financial advice.",
    }
    header.update(run_info)
    return header


def run_info(now, drop_session_source, yahoo_latest, drop_session):
    """Report fields describing how the drop session was chosen and when the run started."""
    return {
        "drop_session_source": drop_session_source,
        "yahoo_latest_session": yahoo_latest.isoformat() if yahoo_latest else None,
        # True when Yahoo's latest completed ^NSEI bar is older than the drop session
        # (normal at 07:30 IST). A warning only.
        "yahoo_lagging": (yahoo_latest is None or yahoo_latest < drop_session) if drop_session else None,
        "generated_after_open": now.time() >= MARKET_OPEN,
    }


def create_final_report(header, results, analysed_tickers):
    valid = [item for item in results if isinstance(item, dict) and "error" not in item]
    valid.sort(key=lambda item: float(item.get("overall_score") or 0), reverse=True)
    report = dict(header)
    report.update({
        "stocks_selected": len(valid),
        "analysed_tickers": analysed_tickers,
        "probabilities_adjusted": sum(1 for item in valid if item.get("probability_adjusted")),
        "ranked_candidates": valid,
    })
    failed = [item for item in results if isinstance(item, dict) and "error" in item]
    if failed:
        report["failed_candidates"] = failed
    return report


def error_report(now, reason, problems=None, drop_session=None, extra=None):
    report = {
        "status": "ERROR",
        "generated_at": now.isoformat(),
        "timezone": "Asia/Kolkata",
        "description": "AI-generated stock recovery analysis",
        "drop_session_date": drop_session.isoformat() if drop_session else None,
        "error": reason,
        "problems": problems or [],
        "stocks_selected": 0,
        "ranked_candidates": [],
        "warning": "No picks were published because the price data failed a freshness check.",
    }
    report.update(extra or {})
    return report


def yahoo_latest_session(now):
    """Yahoo's latest completed ^NSEI session before today, or None. Informational only."""
    try:
        return latest_completed_index_session(now, yf_module=get_yf())
    except Exception as exc:
        print(f"Yahoo ^NSEI lookup failed (warning only): {exc}")
        return None, []

# ============================ MAIN APPLICATION ============================
def main(event=None, store=None, bedrock_client=None):
    event = event if isinstance(event, dict) else {}
    store = store or S3Store()
    now = ist_now(event.get("as_of"))
    today = now.date()
    prefix = date_prefix(today)
    print("\n" + "=" * 46 + "\n       AI STOCK RECOVERY AGENT\n" + "=" * 46)
    print(f"India time: {now.isoformat()}")
    print(f"Drop threshold: {DROP_THRESHOLD:.2f}%")
    print(f"Maximum candidates: {MAX_STOCKS}")
    print(f"Bedrock model: {BEDROCK_MODEL_ID}")
    print(f"S3 bucket: {S3_BUCKET}")

    # Our own 16:15 evening files decide the drop session (common.drop_session).
    choice = evening.choose_drop_session(store.read_json, today)
    print("Evening files, walking back from yesterday:\n  " + "\n  ".join(choice.walked))
    yahoo_latest, index_dates = yahoo_latest_session(now)
    drop_session = choice.session if choice.kind != evening.YAHOO_FALLBACK else yahoo_latest
    print(f"Yahoo latest completed ^NSEI session before {today}: {yahoo_latest}")

    def fail(reason, problems=None, extra=None):
        info = {"generated_after_open": now.time() >= MARKET_OPEN}
        info.update(extra or {})
        store.write_json(error_report(now, reason, problems, drop_session, info), f"{prefix}/{REPORT_FILENAME}")
        raise StaleSessionError(reason + (": " + "; ".join(problems) if problems else ""))

    if choice.kind == evening.ERROR:
        print(f"HELD BACK: {choice.reason}")
        fail(choice.reason, [choice.reason], {"missing_file": choice.key, "drop_session_source": evening.EVENING_FILE})

    failed_tickers = []
    if choice.kind == evening.EVENING_FILE:
        source = choice.key
        previous_outlook = choice.report
        print(f"Drop session (from {source}): {drop_session}")
        if yahoo_latest != drop_session:
            print(f"WARNING: Yahoo's latest ^NSEI session is {yahoo_latest}, not {drop_session} (Yahoo lagging)")
        candidates, failed_tickers = evening_snapshot(previous_outlook, drop_session)
        print(f"Using the {len(candidates)} stocks from {source}: {[c['ticker'] for c in candidates]}")
        eligible_count = previous_outlook.get("stocks_eligible", len(candidates))
        scanned = previous_outlook.get("stocks_with_session_bar", len(candidates))
        newer = newer_outlook_sessions(store, drop_session, today)
        if newer:
            problems = [
                "The 16:15 outlook already covered newer session(s) "
                + ", ".join(sorted(d.isoformat() for d in newer))
                + f"; drop session {drop_session} is stale"
            ]
            fail(f"Drop session {drop_session} is not the previous completed session", problems,
                 {"drop_session_source": evening.EVENING_FILE})
        if previous_outlook.get("candidates") and not candidates:
            fail(f"None of the stocks in {source} has drop-session prices", None,
                 {"drop_session_source": evening.EVENING_FILE})
    else:
        # No evening file in the window: the old Yahoo screen, recorded as such.
        print(f"FALLBACK to Yahoo screening: {choice.reason}")
        print(f"Drop session (latest completed ^NSEI session before {today}): {drop_session}")
        extra = {"drop_session_source": evening.YAHOO_FALLBACK}
        if drop_session is None:
            fail(f"No completed ^NSEI session found before {today.isoformat()}", None, extra)
        source = "screening"
        snapshot, failed_tickers, stock_bar_dates = get_market_snapshot(list(NIFTY_50), drop_session, today)
        # An empty snapshot means the data provider failed; don't disguise it as
        # a successful run with zero eligible stocks.
        if not snapshot:
            fail("Market scan returned no valid stock data; check Yahoo Finance/network logs", None, extra)
        candidates, eligible_count = select_candidates(snapshot)
        scanned = len(snapshot)
        problems = drop_session_problems(
            now, drop_session, index_dates, None, newer_outlook_sessions(store, drop_session, today),
            candidates, stock_bar_dates,
        )
        if problems:
            print("DROP SESSION CHECK FAILED:\n  " + "\n  ".join(problems))
            fail(f"Drop session {drop_session} is not the previous completed session", problems, extra)
        print(f"Drop session check passed: {drop_session}")

    header = report_header(
        now, drop_session, source, scanned, eligible_count,
        run_info(now, evening.EVENING_FILE if choice.kind == evening.EVENING_FILE else evening.YAHOO_FALLBACK,
                 yahoo_latest, drop_session),
    )
    if failed_tickers:
        header["tickers_without_drop_session_bar"] = failed_tickers

    if not candidates:
        report = create_final_report(header, [], [])
        report["message"] = (
            f"No Nifty 50 stock fell {abs(DROP_THRESHOLD):.0f}% or more on {drop_session}; no picks today."
            if source != "screening" else "Market scan completed; no stocks met the decline threshold."
        )
        location = store.write_json(report, f"{prefix}/{REPORT_FILENAME}")
        print(f"No eligible stocks. Report saved to {location}")
        return report

    dataset = []
    for candidate in candidates:
        try:
            dataset.append(build_stock_record(candidate, now, drop_session))
        except Exception as exc:
            print(f"Failed to build dataset for {candidate['ticker']}: {exc}")
        time.sleep(0.5)

    # Yahoo may not have the drop-session bar in the downloaded history yet
    # (07:30 lag). The analysis is unchanged; flag it in the report.
    lagging_history = [
        record["ticker"] for record in dataset
        if ((record.get("historical") or {}).get("latest") or {}).get("date") != drop_session.isoformat()
    ]
    if lagging_history:
        header["history_without_drop_session_bar"] = lagging_history
        print(f"WARNING: Yahoo history lacks the {drop_session} bar for {lagging_history}")

    dataset_location = store.write_json(dataset, f"{prefix}/{DATASET_FILENAME}")
    print(f"Raw dataset stored at: {dataset_location}")

    ai_results = []
    if event.get("skip_bedrock"):
        print("Skipping Bedrock (dry run)")
    else:
        for record in dataset:
            ai_results.append(analyze_with_bedrock(record, bedrock_client))
            time.sleep(0.5)

    report = create_final_report(header, ai_results, [record["ticker"] for record in dataset])
    report_location = store.write_json(report, f"{prefix}/{REPORT_FILENAME}")

    print("\n" + "=" * 46 + "\n             AI RECOVERY REPORT\n" + "=" * 46)
    for index, stock in enumerate(report["ranked_candidates"], start=1):
        print(
            f"{index}. {stock.get('ticker')} - {stock.get('verdict')} | "
            f"Score: {stock.get('overall_score')} | "
            f"Direction: {stock.get('predicted_direction')} | "
            f"Probability positive: {stock.get(PROBABILITY_KEY)}% | "
            f"Expected move: {stock.get(MOVE_KEY)}% | Risk: {stock.get('risk_score')}"
        )
    print(f"Dataset: {dataset_location}\nReport: {report_location}")
    return report

# ============================ AWS LAMBDA HANDLER ============================
def lambda_handler(event, context):
    request_id = getattr(context, "aws_request_id", "local-run") if context else "local-run"
    print("=" * 46 + "\nAWS Lambda Stock AI Agent started")
    print(f"Request ID: {request_id}\n" + "=" * 46)
    try:
        report = main(event)
    except Exception as exc:
        # Re-raise so the invocation is recorded as failed (Errors metric,
        # async retries) instead of a silent 500 body.
        print(f"FATAL ERROR: {exc}")
        raise
    return {
        "statusCode": 200,
        "body": json.dumps({
            "message": "Stock AI analysis completed",
            "s3_bucket": S3_BUCKET,
            "date_prefix": date_prefix(parse_date(report["generated_at"])),
            "drop_session_date": report.get("drop_session_date"),
            "candidate_source": report.get("candidate_source"),
            "drop_session_source": report.get("drop_session_source"),
            "stocks_scanned": report.get("stocks_scanned", 0),
            "stocks_eligible": report.get("stocks_eligible", 0),
            "stocks_analyzed": report.get("stocks_selected", 0),
        }),
    }


def _cli():
    parser = argparse.ArgumentParser(description="Run the morning report locally.")
    parser.add_argument("--as-of", help="IST time to run as, e.g. 2026-12-15T07:30:00+05:30")
    parser.add_argument("--dry-run", action="store_true", help="read/write local folders instead of S3")
    parser.add_argument("--input-dir", help="dry run: folder laid out like the bucket (YYYY/MM/DD/...)")
    parser.add_argument("--output-dir", default="dry-run-output", help="dry run: where to write")
    parser.add_argument("--skip-bedrock", action="store_true")
    args = parser.parse_args()
    event = {"as_of": args.as_of, "skip_bedrock": args.skip_bedrock}
    if args.dry_run:
        report = main(event, store=LocalStore(args.input_dir, args.output_dir))
        print(json.dumps({k: report.get(k) for k in (
            "status", "drop_session_date", "drop_session_source", "candidate_source",
            "yahoo_latest_session", "yahoo_lagging", "generated_after_open", "analysed_tickers",
            "history_without_drop_session_bar", "error",
        )}, indent=2))
    else:
        print(json.dumps(lambda_handler(event, None), indent=2))


if __name__ == "__main__":
    _cli()
