"""The build-up verdict: is there a sustained increase of radar-bright area, and the text.

A *build-up month* adds clearly more new radar-bright area than a normal month (the
background), and much more than disappeared in the same month. A build-up is a run of at
least ``buildup_min_months`` such months. With a month-to-month baseline, something that
arrives and stays is "new" in one month only, so a single build-up month also counts if
its area does not disappear again later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any

import numpy as np

from pixel_patrol.data.timeline import TimeWindow

if TYPE_CHECKING:
    from pixel_patrol.analysis.buildup import BuildupParams, MonthChange, Zone

WINTER_MONTHS = (12, 1, 2, 3)
LOW_CONFIDENCE_PREFIX = "LOW-CONFIDENCE: "


@dataclass
class Verdict:
    """Conclusion of a build-up analysis.

    Attributes:
        buildup: Whether a build-up was detected.
        headline: One-line conclusion.
        lines: Explanation, one sentence per item.
        new_ha: New radar-bright area per study month.
        background_ha: New area of a typical month (25th percentile).
        peak_month: Month with the most new area.
        buildup_months: The months that make up the build-up.
        low_confidence: Found only by a high-sensitivity rescan.
    """

    buildup: bool
    headline: str
    lines: list[str]
    new_ha: list[float] = field(default_factory=list)
    background_ha: float = 0.0
    peak_month: date | None = None
    buildup_months: list[date] = field(default_factory=list)
    low_confidence: bool = False

    def mark_low_confidence(self, reasons: list[str]) -> None:
        """Flag the verdict as found by a high-sensitivity rescan, explaining why."""
        self.low_confidence = True
        self.headline = LOW_CONFIDENCE_PREFIX + self.headline
        self.lines = [*reasons, *self.lines]

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly summary."""
        return {
            "buildup": self.buildup,
            "headline": self.headline,
            "lines": self.lines,
            "low_confidence": self.low_confidence,
            "new_ha": self.new_ha,
            "background_ha": self.background_ha,
            "peak_month": _ym(self.peak_month) if self.peak_month else None,
            "buildup_months": [_ym(day) for day in self.buildup_months],
        }


@dataclass(frozen=True)
class _Series:
    """Monthly areas used by the verdict, plus the derived build-up months."""

    months: list[TimeWindow]
    new: list[float]
    removed: list[float]
    compared: list[int]  # indices of the months that were compared
    flagged: list[bool]  # build-up month?
    background: float


def decide_verdict(
    months: list[TimeWindow],
    changes: list[MonthChange],
    zones: list[Zone],
    params: BuildupParams,
    baseline: str,
    compared_with: str,
) -> Verdict:
    """Decide whether there is a build-up and explain the result.

    Args:
        months: The study months.
        changes: Radar change per month.
        zones: All zones (increase and decrease).
        params: Thresholds.
        baseline: The baseline id, e.g. ``"previous_month"``.
        compared_with: The baseline in words, e.g. ``"the previous month"``.
    """
    new = [change.new_ha or 0.0 for change in changes]
    removed = [change.removed_ha or 0.0 for change in changes]
    compared = [i for i, change in enumerate(changes) if change.compared]
    if not any(new):
        return Verdict(
            buildup=False,
            headline="No significant new radar-bright areas found.",
            lines=[f"{len(compared)} month(s) compared with {compared_with}."],
            new_ha=new,
        )

    # The 25th percentile stays robust even if the build-up spans half of the period.
    background = float(np.percentile([new[i] for i in compared], 25))
    minimum = max(params.buildup_min_ha, params.background_factor * background)
    flagged = [n >= minimum and n >= 2 * r for n, r in zip(new, removed, strict=True)]
    series = _Series(months, new, removed, compared, flagged, background)

    run = _longest_run(flagged)
    is_buildup = len(run) >= params.buildup_min_months
    if baseline == "previous_month" and not is_buildup:
        lasting = _lasting_arrivals(series)
        if lasting:
            run, is_buildup = [max(lasting, key=lambda i: new[i])], True
    peak = int(np.argmax(new))

    removed_background = float(np.percentile([removed[i] for i in compared], 25))
    lines = [
        f"Each month compared with {compared_with}.",
        f"Normal background: about {background:.1f} ha/month of new and "
        f"{removed_background:.1f} ha/month of removed radar-bright area (ordinary change).",
    ]
    if is_buildup:
        lines += _buildup_lines(series, run, peak, zones, params, baseline)
    lines += _decrease_lines(series, removed_background, zones, params, compared_with)
    lines += _zone_lines(zones)
    lines += _winter_lines(series, run if is_buildup else [])

    if is_buildup:
        headline = (
            f"BUILD-UP DETECTED: {_month(months[run[0]])} – {_month(months[run[-1]])}, "
            f"peak {new[peak]:.1f} ha of new metal/structure-like radar returns "
            f"in {_month(months[peak])}"
        )
    else:
        headline = (
            f"NO CLEAR BUILD-UP: largest month {_month(months[peak])} with {new[peak]:.1f} ha "
            f"(background {background:.1f} ha)"
        )
    return Verdict(
        buildup=is_buildup,
        headline=headline,
        lines=lines,
        new_ha=new,
        background_ha=background,
        peak_month=months[peak].start,
        buildup_months=[months[i].start for i in run] if is_buildup else [],
    )


def _longest_run(flags: list[bool]) -> list[int]:
    """Indices of the longest run of consecutive true values (the first one if tied)."""
    longest: list[int] = []
    current: list[int] = []
    for index, flag in enumerate(flags):
        current = [*current, index] if flag else []
        if len(current) > len(longest):
            longest = current
    return longest


def _lasting_arrivals(series: _Series) -> list[int]:
    """Build-up months whose new area is not removed again in the following months."""
    last = len(series.months) - 1
    return [
        i
        for i, flag in enumerate(series.flagged)
        if flag and i < last and sum(series.removed[i + 1 :]) < 0.5 * series.new[i]
    ]


def _buildup_lines(
    series: _Series,
    run: list[int],
    peak: int,
    zones: list[Zone],
    params: BuildupParams,
    baseline: str,
) -> list[str]:
    months, new = series.months, series.new
    growth = " → ".join(f"{new[i]:.1f}" for i in run)
    times_background = new[peak] / max(series.background, 0.1)
    lines = [
        f"Build-up from {_month(months[run[0]])} to {_month(months[run[-1]])}: new area grew "
        f"{growth} ha (peak {new[peak]:.1f} ha in {_month(months[peak])}, "
        f"{times_background:.0f}× background)."
    ]
    # Zones that peak during the build-up may have shown first signs before it.
    run_months = {months[i].start for i in run}
    starts = sorted(
        (zone.first, zone.id)
        for zone in zones
        if zone.kind == "more" and zone.peak in run_months and zone.first is not None
    )
    if starts and starts[0][0] != months[run[0]].start:
        lines.append(f"First signs already in {starts[0][0]:%b %Y} (Zone {starts[0][1]}).")
    lines.append(_aftermath_line(series, run, zones, params, baseline))
    return lines


def _aftermath_line(
    series: _Series, run: list[int], zones: list[Zone], params: BuildupParams, baseline: str
) -> str:
    """What happened after the build-up: did the new area stay?"""
    months, new = series.months, series.new
    after = run[-1] + 1
    if after >= len(months):
        return "Still elevated at the end of the period."
    period = f"{_month(months[after])} – {_month(months[-1])}"
    if baseline == "previous_month":
        later_removed = sum(series.removed[after:])
        stayed = later_removed < 0.5 * sum(new[i] for i in run)
        outcome = "most of it stayed." if stayed else "much of it left again."
        return (
            f"Afterwards ({period}): {later_removed:.1f} ha of radar-bright area "
            f"disappeared again → {outcome}"
        )
    minimum = max(params.buildup_min_ha, params.background_factor * series.background)
    gone = new[after] < minimum
    staying = [z.id for z in zones if z.kind == "more" and z.still_there_at_end]
    if gone and staying:
        outcome = (
            f"below the build-up threshold, but zone(s) {', '.join(staying)} are still "
            "active at the end: partly still there."
        )
    else:
        outcome = "back to background: most of it left." if gone else "still elevated."
    return f"Afterwards, {_month(months[after])}: {new[after]:.1f} ha → {outcome}"


def _decrease_lines(
    series: _Series,
    removed_background: float,
    zones: list[Zone],
    params: BuildupParams,
    compared_with: str,
) -> list[str]:
    minimum = max(params.buildup_min_ha, params.background_factor * removed_background)
    months_with_loss = [
        _month(series.months[i])
        for i, (n, r) in enumerate(zip(series.new, series.removed, strict=True))
        if r >= minimum and r >= 2 * n
    ]
    if not months_with_loss:
        return []
    largest = [z for z in zones if z.kind == "less"][:3]
    mainly = "; ".join(f"zone {z.id} ({z.area_ha} ha at {_position(z)})" for z in largest)
    return [
        f"Decrease: less radar-bright area than {compared_with} in "
        f"{', '.join(months_with_loss)} (up to {max(series.removed):.1f} ha)"
        + (f", mainly {mainly}" if mainly else "")
        + "."
    ]


def _zone_lines(zones: list[Zone]) -> list[str]:
    increases = [z for z in zones if z.kind == "more" and z.active_months]
    lines = []
    for zone in increases[:4]:
        if zone.optical_confirmed:
            confirmed = ", ".join(f"{month:%b %Y}" for month in zone.optical_confirmed)
            optical = f"optical confirms ({confirmed})"
        elif zone.optical_tested:
            optical = "not confirmed by optical"
        else:
            optical = "no clear optical image"
        ending = {True: "; still there at the end.", False: "; gone at the end.", None: "."}
        lines.append(
            f"Zone {zone.id}: {zone.area_ha} ha at {_position(zone)}, "
            f"{zone.first:%b %Y} → {zone.last:%b %Y}, strongest {zone.peak:%b %Y}; "
            f"{optical}{ending[zone.still_there_at_end]}"
        )
    confirmed_zones = [z for z in increases if z.optical_confirmed]
    tested_zones = [z for z in increases if z.optical_tested]
    lines.append(
        f"Optical (Sentinel-2) confirms {len(confirmed_zones)} of {len(tested_zones)} "
        "'more' zones that had a clear image while active."
    )
    return lines


def _winter_lines(series: _Series, run: list[int]) -> list[str]:
    singles = [i for i, flag in enumerate(series.flagged) if flag and i not in run]
    winter = [i for i in singles if series.months[i].start.month in WINTER_MONTHS]
    if not winter:
        return []
    return [
        "Single-month winter spike(s) in "
        + ", ".join(_month(series.months[i]) for i in winter)
        + ": often snow/ice on paved surfaces rather than objects; check the zone strips."
    ]


def _month(window: TimeWindow) -> str:
    return f"{window.start:%B %Y}"


def _ym(day: date) -> str:
    return f"{day:%Y-%m}"


def _position(zone: Zone) -> str:
    return f"{zone.lat:.4f}N {zone.lon:.4f}E"
