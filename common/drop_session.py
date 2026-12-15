"""Which session the 07:30 IST morning report analyses.

Our own 16:15 IST evening file (``YYYY/MM/DD/next_trading_day_report.json``)
decides, not Yahoo. At 07:30 Yahoo often has not added the previous day's
daily candle yet, for the index or for stocks, even with explicit start/end
dates, so "latest ^NSEI bar" can be one session too old.

Walk back one calendar day at a time from yesterday (IST), up to
MAX_LOOKBACK_DAYS. For each day D:

- evening file exists, COMPLETED, session_date == D  -> D is the drop session
  (even with zero candidates: no stock fell enough, publish zero picks).
- missing or SKIPPED, and D is a weekend or NSE holiday -> keep walking.
- missing, SKIPPED or FAILED on a normal NSE weekday -> the 16:15 run failed on a
  real trading day: ERROR, never fall back to older stocks.
- no evening file at all in the window (the evening job is not running, e.g. a
  fresh environment) -> fall back to the Yahoo screen.

Files written before the outlook Lambda recorded ``status`` have none; such a
file counts as COMPLETED when its session_date is D and it has a candidates list.
"""

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

EVENING_FILENAME = "next_trading_day_report.json"
MAX_LOOKBACK_DAYS = 10
HOLIDAYS_PATH = Path(__file__).with_name("nse_holidays.json")

EVENING_FILE = "evening_file"
YAHOO_FALLBACK = "yahoo_fallback"
ERROR = "error"


def evening_key(day):
    return f"{day.strftime('%Y/%m/%d')}/{EVENING_FILENAME}"


def load_holidays(path=HOLIDAYS_PATH):
    """(holiday dates, years the file covers)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    holidays, years = set(), set()
    for year, entries in (data.get("years") or {}).items():
        years.add(int(year))
        holidays.update(date.fromisoformat(entry["date"]) for entry in entries)
    return holidays, years


def is_non_trading_day(day, holidays, covered_years):
    """True for weekends and listed NSE holidays, False for a normal session,
    None for a weekday in a year the holiday file does not cover yet."""
    if day.weekday() >= 5:
        return True
    if day in holidays:
        return True
    if day.year not in covered_years:
        return None
    return False


@dataclass
class DropSessionChoice:
    kind: str                      # EVENING_FILE, YAHOO_FALLBACK or ERROR
    session: date = None           # drop session (EVENING_FILE) or the failed trading day (ERROR)
    key: str = None                # S3 key of the evening file used, or the one that is missing/bad
    report: dict = None            # the evening file (EVENING_FILE)
    reason: str = None             # ERROR / YAHOO_FALLBACK explanation
    walked: list = field(default_factory=list)  # what each day looked like, for the log


def _status(report):
    return str(report.get("status") or "").upper() or None


def _is_completed(report, day):
    if not isinstance(report, dict):
        return False
    status = _status(report)
    if status not in (None, "COMPLETED"):
        return False
    if str(report.get("session_date") or "")[:10] != day.isoformat():
        return False
    return isinstance(report.get("candidates", []), list)


def choose_drop_session(read_json, today, holidays=None, covered_years=None,
                        max_days=MAX_LOOKBACK_DAYS):
    """Apply the rules above. ``read_json(key)`` returns the object or None."""
    if holidays is None or covered_years is None:
        holidays, covered_years = load_holidays()
    walked, seen_any_file, first_problem = [], False, None

    for offset in range(1, max_days + 1):
        day = today - timedelta(days=offset)
        key = evening_key(day)
        report = read_json(key)
        if report is not None:
            seen_any_file = True
        if _is_completed(report, day):
            walked.append(f"{day} COMPLETED")
            if first_problem:
                break
            return DropSessionChoice(EVENING_FILE, day, key, report, walked=walked)

        status = _status(report) if isinstance(report, dict) else None
        state = "missing" if report is None else f"status {status or 'none'}, session_date {report.get('session_date')}"
        closed = is_non_trading_day(day, holidays, covered_years)
        walked.append(f"{day} {state} ({'closed' if closed else 'calendar unknown' if closed is None else 'trading day'})")
        skippable = report is None or status == "SKIPPED"
        if closed and skippable:
            continue
        if closed:
            # A non-session day whose file is odd (FAILED, wrong date): nothing to analyse there.
            continue
        if first_problem is None:
            if closed is None:
                why = (f"{key} is {state} and {day} is a weekday in {day.year}, which "
                       f"common/nse_holidays.json does not cover; cannot tell a holiday from a failed run")
            elif report is None:
                why = f"{key} is missing for trading day {day}; the 16:15 outlook run did not write it"
            else:
                why = f"{key} is not a completed outlook for trading day {day} ({state})"
            first_problem = DropSessionChoice(ERROR, day, key, report, reason=why)
        # Keep reading the window only to learn whether the evening job runs at all.

    if first_problem is not None:
        if seen_any_file:
            first_problem.walked = walked
            return first_problem
        return DropSessionChoice(
            YAHOO_FALLBACK, reason=f"No evening file in the last {max_days} days ({first_problem.reason})",
            walked=walked,
        )
    return DropSessionChoice(
        YAHOO_FALLBACK, reason=f"No completed evening file in the last {max_days} days", walked=walked,
    )
