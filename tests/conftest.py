import importlib.util
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("AWS_REGION", "us-east-1")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

# NSE holiday in the user's data.
HOLIDAYS = {date(2026, 11, 24)}


def trading_days(start, end):
    """Weekdays from start to end inclusive, minus HOLIDAYS."""
    day, out = start, []
    while day <= end:
        if day.weekday() < 5 and day not in HOLIDAYS:
            out.append(day)
        day += timedelta(days=1)
    return out


def load_app(name):
    """Import <name>/app.py under a unique module name (all three files are app.py)."""
    module_name = f"{name}_app"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, ROOT / name / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def bars_frame(closes):
    """Yahoo-like daily frame: tz-aware IST midnight index, Close and Volume columns."""
    if not closes:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    dates = sorted(closes)
    index = pd.DatetimeIndex([pd.Timestamp(d).tz_localize("Asia/Kolkata") for d in dates])
    values = [closes[d] for d in dates]
    return pd.DataFrame(
        {"Open": values, "High": values, "Low": values, "Close": values, "Volume": [1000] * len(values)},
        index=index,
    )


class FakeYF:
    """Stands in for the yfinance module. ``series[ticker] = {date: close}``."""

    def __init__(self, series, names=None):
        self.series = series
        self.names = names or {}
        self.calls = []

    def Ticker(self, ticker):
        fake = self

        class _Ticker:
            @property
            def info(self):
                return {"longName": fake.names.get(ticker, ticker.removesuffix(".NS"))}

            def history(self, start=None, end=None, period=None, **_kwargs):
                fake.calls.append({"ticker": ticker, "start": start, "end": end, "period": period})
                if period is not None:
                    raise AssertionError("period= must not be used; pass explicit start/end")
                lo, hi = date.fromisoformat(start), date.fromisoformat(end)
                data = {d: c for d, c in fake.series.get(ticker, {}).items() if lo <= d < hi}
                return bars_frame(data)

        return _Ticker()


class FakeBedrock:
    """Returns queued tool inputs from converse(); records the requests."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def converse(self, **kwargs):
        self.requests.append(kwargs)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        tool_name = kwargs["toolConfig"]["tools"][0]["toolSpec"]["name"]
        return {"output": {"message": {"role": "assistant", "content": [
            {"toolUse": {"toolUseId": "t1", "name": tool_name, "input": dict(answer)}}
        ]}}, "stopReason": "tool_use"}


@pytest.fixture
def fake_bedrock():
    return FakeBedrock
