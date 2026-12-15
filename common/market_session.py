"""Which NSE session is the latest completed one, and how to download it.

Both the 07:30 IST morning report and the 16:00 IST next-trading-day outlook
use these helpers, so they agree on the session they analyse.

Every date here is an Asia/Kolkata calendar date. Price downloads always pass
an explicit start/end: yfinance's ``end`` is exclusive, so ``end`` is the day
after the last date we want.

At 07:30 IST Yahoo often has not yet added the previous day's daily candle,
with or without explicit dates, so the morning report does not use Yahoo to
pick its drop session: see common.drop_session.
"""

from datetime import date, datetime, time as clock_time, timedelta
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
NIFTY_INDEX_TICKER = "^NSEI"
# NSE cash market closes 15:30 IST. Treat today's session as completed only
# after 15:45, which leaves a short buffer for the close to publish.
SESSION_COMPLETE_AFTER = clock_time(15, 45)
DEFAULT_LOOKBACK_DAYS = 15


def ist_now(as_of=None):
    """Current time in IST. ``as_of`` (ISO string or datetime) overrides it for backfills and tests."""
    if as_of is None:
        return datetime.now(IST)
    value = as_of if isinstance(as_of, datetime) else datetime.fromisoformat(str(as_of))
    if value.tzinfo is None:
        return value.replace(tzinfo=IST)
    return value.astimezone(IST)


def date_prefix(value):
    return value.strftime("%Y/%m/%d")


def index_date(index_value):
    """Exchange-local calendar date of a Yahoo daily bar."""
    import pandas as pd  # imported lazily: keeps Lambda init short

    ts = pd.Timestamp(index_value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(IST).tz_localize(None)
    return ts.date()


def latest_completed_session(session_dates, now, include_today=False):
    """Latest session in ``session_dates`` that has finished as of ``now`` (IST).

    ``session_dates`` are dates that actually have a daily bar, so weekends and
    NSE holidays drop out without a holiday calendar.

    - ``include_today=False`` (morning report): the latest session strictly
      before today's IST date.
    - ``include_today=True`` (after-close outlook): today's session counts
      once it is past 15:45 IST and today has a bar.

    Returns None when no qualifying session exists.
    """
    now = ist_now(now)
    today = now.date()
    today_done = include_today and now.time() >= SESSION_COMPLETE_AFTER
    eligible = [
        d for d in set(session_dates)
        if d < today or (today_done and d == today)
    ]
    return max(eligible) if eligible else None


def download_daily(ticker, through, lookback_days=DEFAULT_LOOKBACK_DAYS, yf_module=None):
    """Daily bars from ``through - lookback_days`` up to and including ``through`` (an IST date)."""
    if yf_module is None:
        import yfinance as yf_module
    start = through - timedelta(days=lookback_days)
    end = through + timedelta(days=1)  # yfinance end is exclusive
    return yf_module.Ticker(ticker).history(
        start=start.isoformat(),
        end=end.isoformat(),
        interval="1d",
        auto_adjust=True,
        actions=False,
    )


def closes_by_date(history):
    """Sorted [(date, (close, volume))] for bars with a valid positive close."""
    if history is None or getattr(history, "empty", True) or "Close" not in history.columns:
        return []
    by_date = {}
    for index_value, row in history.iterrows():
        try:
            close = float(row.get("Close"))
        except (TypeError, ValueError):
            continue
        if not close or close != close or close <= 0:  # None/NaN/non-positive
            continue
        volume = row.get("Volume") if "Volume" in history.columns else None
        try:
            volume = int(volume) if volume is not None and volume == volume else 0
        except (TypeError, ValueError):
            volume = 0
        by_date[index_date(index_value)] = (close, volume)
    return sorted(by_date.items())


def bar_dates(history):
    return [d for d, _ in closes_by_date(history)]


def session_move(history, session_date):
    """Close on ``session_date`` versus the previous available session close."""
    closes = closes_by_date(history)
    actual = next((item for item in closes if item[0] == session_date), None)
    previous = [item for item in closes if item[0] < session_date]
    if actual is None or not previous:
        return None
    previous_date, (previous_close, _volume) = previous[-1]
    actual_date, (close, volume) = actual
    change = ((close - previous_close) / previous_close) * 100
    return {
        "session_date": actual_date.isoformat(),
        "previous_session_date": previous_date.isoformat(),
        "previous_close": round(previous_close, 2),
        "close": round(close, 2),
        "change_percent": round(change, 2),
        "change_percent_raw": change,
        "volume": volume,
    }


def latest_completed_index_session(now, include_today=False, yf_module=None):
    """Latest completed session according to the Nifty 50 index (^NSEI) bars."""
    now = ist_now(now)
    history = download_daily(NIFTY_INDEX_TICKER, now.date(), yf_module=yf_module)
    dates = bar_dates(history)
    return latest_completed_session(dates, now, include_today=include_today), dates


def sessions_with_quorum(date_lists, minimum):
    """Dates on which at least ``minimum`` of the given tickers have a bar."""
    counts = {}
    for dates in date_lists:
        for d in set(dates):
            counts[d] = counts.get(d, 0) + 1
    return sorted(d for d, n in counts.items() if n >= minimum)


def parse_date(value):
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])
