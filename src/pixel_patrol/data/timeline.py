"""Turn a human-friendly lookback ("last week", "3m", "2024-01-01..2024-06-01") into a time window."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from dateutil.relativedelta import relativedelta

_ALIASES = {
    "last week": relativedelta(weeks=1),
    "week": relativedelta(weeks=1),
    "last month": relativedelta(months=1),
    "month": relativedelta(months=1),
    "last quarter": relativedelta(months=3),
    "last year": relativedelta(years=1),
    "year": relativedelta(years=1),
}
_UNITS = {"d": "days", "w": "weeks", "m": "months", "y": "years"}


@dataclass(frozen=True)
class TimeWindow:
    start: date
    end: date

    @property
    def extent(self) -> list[str]:
        """openEO temporal_extent; end is exclusive so we add one day."""
        return [self.start.isoformat(), (self.end + timedelta(days=1)).isoformat()]

    def shift(self, delta: relativedelta) -> TimeWindow:
        return TimeWindow(self.start - delta, self.end - delta)

    def previous_year(self) -> TimeWindow:
        """Same calendar window one year earlier (seasonally aligned baseline)."""
        return self.shift(relativedelta(years=1))

    def contains(self, d: date) -> bool:
        return self.start <= d <= self.end

    def split(self, fraction: float = 0.25) -> tuple[TimeWindow, TimeWindow]:
        """Split into a 'before' window (first part) and an 'after' window (last part).

        Single S2 acquisitions are often cloudy, so we composite each window.
        """
        days = (self.end - self.start).days
        span = max(int(days * fraction), 1)
        before = TimeWindow(self.start, self.start + timedelta(days=span))
        after = TimeWindow(self.end - timedelta(days=span), self.end)
        return before, after


def parse_lookback(spec: str, end: date | None = None) -> TimeWindow:
    end = end or date.today()
    s = spec.strip().lower()

    if ".." in s:  # explicit range
        a, b = s.split("..", 1)
        tw = TimeWindow(date.fromisoformat(a.strip()), date.fromisoformat(b.strip()))
    elif s in _ALIASES:
        tw = TimeWindow(end - _ALIASES[s], end)
    elif m := re.fullmatch(r"(?:last\s+)?(\d+)\s*([dwmy])\w*", s):
        n, unit = int(m.group(1)), _UNITS[m.group(2)]
        tw = TimeWindow(end - relativedelta(**{unit: n}), end)
    else:
        raise ValueError(
            f"Can't parse lookback {spec!r}. Use 'last week|month|year', '10d', '3m', "
            "'1y' or 'YYYY-MM-DD..YYYY-MM-DD'."
        )
    if tw.start >= tw.end:
        raise ValueError("Start must be before end")
    return tw
