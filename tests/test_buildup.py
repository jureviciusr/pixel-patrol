from dataclasses import dataclass
from datetime import date

import numpy as np
import pytest

from pixel_patrol.analysis import buildup
from pixel_patrol.analysis.change import ChangeMap, RadarDifferenceDetector
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.data.timeline import month_windows
from tests.synthetic import every, radar_stack, step

H = W = 70
END = date(2021, 6, 30)
MONTHS = month_windows(date(2021, 1, 1), END)
CLASSIC = RadarDifferenceDetector()


def two_years(objects=None, seed=0) -> ImageStack:
    """2020-01..2021-06 every 5 days; default: equipment (2.6 ha, +9 dB) Mar..May 2021."""
    effects = objects or [
        (step(date(2021, 3, 1), 9.0, date(2021, 5, 31)), slice(27, 43), slice(27, 43))
    ]
    return radar_stack(every(5, date(2020, 1, 1), 110), (H, W), effects, seed=seed)


def half_year(effect, seed=3) -> ImageStack:
    """2021-01..2021-06 every 3 days; ``effect(date)`` dB on a 1 ha box."""
    return radar_stack(
        every(3, date(2021, 1, 1), 60), (H, W), [(effect, slice(30, 40), slice(30, 40))], seed=seed
    )


def aoi_region() -> np.ndarray:
    region = np.zeros((H, W), bool)
    region[20:50, 20:50] = True
    return region


def test_reference_windows():
    months = MONTHS[:3]
    assert buildup.reference_windows(months, "previous_month") == [None, months[0], months[1]]
    assert buildup.reference_windows(months, "first_month") == [None, months[0], months[0]]
    assert buildup.reference_windows(months, "previous_year")[0].start == date(2020, 1, 1)
    assert buildup.data_start(months, "previous_month") == date(2021, 1, 1)


def test_buildup_detected_and_timed():
    result = buildup.analyse(two_years(), None, MONTHS, CLASSIC, baseline="previous_year")
    verdict = result.verdict
    assert verdict.buildup
    assert verdict.buildup_months == [date(2021, 3, 1), date(2021, 4, 1), date(2021, 5, 1)]
    zone = next(z for z in result.zones if z.kind == "more")
    assert (zone.first, zone.last) == (date(2021, 3, 1), date(2021, 5, 1))
    assert zone.still_there_at_end is False


def test_month_to_month_gradual_buildup():
    """More equipment arrives every month Mar..May: each month adds new area."""
    objects = [
        (step(date(2021, 3, 1), 9.0), slice(16, 34), slice(16, 34)),  # 3.2 ha each, inside
        (step(date(2021, 4, 1), 9.0), slice(16, 34), slice(36, 54)),  # the 150 m border
        (step(date(2021, 5, 1), 9.0), slice(36, 54), slice(16, 34)),
    ]
    result = buildup.analyse(two_years(objects), None, MONTHS, CLASSIC)
    assert result.month_changes[0].is_baseline
    assert [(c.new_ha or 0) > 2 for c in result.month_changes[1:]] == [
        False,
        True,
        True,
        True,
        False,
    ]
    assert result.verdict.buildup_months == [date(2021, 3, 1), date(2021, 4, 1), date(2021, 5, 1)]


def test_month_to_month_arrival_that_stays():
    objects = [(step(date(2021, 3, 1), 9.0), slice(27, 43), slice(27, 43))]
    result = buildup.analyse(two_years(objects), None, MONTHS, CLASSIC)
    assert result.verdict.buildup and result.verdict.buildup_months == [date(2021, 3, 1)]


def test_month_to_month_visit_is_not_buildup():
    """Appears in March, gone in April: reversed the next month, so no build-up."""
    objects = [(step(date(2021, 3, 1), 9.0, date(2021, 3, 31)), slice(27, 43), slice(27, 43))]
    result = buildup.analyse(two_years(objects), None, MONTHS, CLASSIC)
    assert result.month_changes[2].new_ha > 2 and result.month_changes[3].removed_ha > 2
    assert not result.verdict.buildup


def test_first_month_baseline_is_cumulative():
    result = buildup.analyse(two_years(), None, MONTHS, CLASSIC, baseline="first_month")
    assert [(c.new_ha or 0) > 2 for c in result.month_changes] == [
        False,
        False,
        True,
        True,
        True,
        False,
    ]


def test_region_restricts_reporting_and_small_aoi_works():
    """A 2.6 ha object in a 4.4 ha AOI, with another object outside the AOI."""
    region = np.zeros((H, W), bool)
    region[25:46, 25:46] = True
    objects = [
        (step(date(2021, 3, 1), 9.0), slice(27, 43), slice(27, 43)),
        (step(date(2021, 3, 1), 9.0), slice(2, 18), slice(50, 66)),  # outside the AOI
    ]
    result = buildup.analyse(two_years(objects), None, MONTHS, CLASSIC, region=region)
    assert 2.0 < result.month_changes[2].new_ha <= region.sum() * 0.01
    assert result.verdict.buildup
    zone = next(z for z in result.zones if z.kind == "more")
    assert zone.mask[region].sum() == zone.mask.sum()  # nothing reported outside the AOI


def test_fallback_not_needed_when_normal_scan_finds_something():
    s1 = half_year(step(date(2021, 3, 1), 9.0))
    result = buildup.analyse_with_fallback(s1, None, MONTHS, CLASSIC, region=aoi_region())
    assert [s.sensitivity for s in result.scans] == ["normal"]
    assert not result.verdict.low_confidence


def test_fallback_finds_weak_change():
    """+3.5 dB on 1 ha from March: below the normal 4 dB threshold."""
    s1 = half_year(step(date(2021, 3, 1), 3.5))
    result = buildup.analyse_with_fallback(s1, None, MONTHS, CLASSIC, region=aoi_region())
    assert not result.scans[0].found and result.scans[-1].found
    assert result.scans[-1].sensitivity == "high"
    assert result.verdict.low_confidence and result.verdict.headline.startswith("LOW-CONFIDENCE")


def test_fallback_cumulative_finds_slow_change():
    """+1.2 dB per month: never 3 dB month to month, but about 6 dB by June."""
    s1 = half_year(lambda day: 1.2 * (day.month - 1))
    result = buildup.analyse_with_fallback(s1, None, MONTHS, CLASSIC, region=aoi_region())
    assert [(s.baseline, s.found) for s in result.scans] == [
        ("previous_month", False),
        ("previous_month", False),
        ("first_month", True),
    ]
    assert result.baseline == "first_month" and result.verdict.low_confidence


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_fallback_stays_quiet_on_pure_noise(seed):
    """No false alarms from speckle alone, even at high sensitivity."""
    s1 = half_year(lambda day: 0.0, seed=seed)
    result = buildup.analyse_with_fallback(s1, None, MONTHS, CLASSIC, region=aoi_region())
    assert len(result.scans) == 3 and not any(s.found for s in result.scans)
    assert not result.verdict.low_confidence
    assert "nothing found either" in result.verdict.lines[-1]


def test_fixed_sensitivity_runs_one_scan():
    s1 = half_year(step(date(2021, 3, 1), 3.5))
    normal = buildup.analyse_with_fallback(
        s1, None, MONTHS, CLASSIC, region=aoi_region(), scan="normal"
    )
    assert len(normal.scans) == 1 and not normal.found_activity
    high = buildup.analyse_with_fallback(
        s1, None, MONTHS, CLASSIC, region=aoi_region(), scan="high"
    )
    assert len(high.scans) == 1 and high.found_activity and not high.verdict.low_confidence


@dataclass(frozen=True)
class OracleDetector:
    """A stand-in for a learned model: reports a known box as changed from April on.

    Shows the plug-in contract: anything with these attributes and methods can drive the
    build-up analysis, including the noise floor (here: no change between half-months).
    """

    name: str = "oracle"
    unit: str = "score"
    border_px: int = 5

    def threshold(self, sensitivity):
        return 0.5

    def compare(self, before, after, valid):
        score = np.zeros(after.shape)
        if after.dates[0] >= date(2021, 4, 1) > before.dates[-1]:
            score[30:45, 30:45] = 1.0
        zeros = np.zeros(after.shape)
        return ChangeMap(increase=score * valid, decrease=zeros, vv_db=zeros, vh_db=score * 5)


def test_any_detector_can_be_plugged_in():
    s1 = half_year(lambda day: 0.0)
    result = buildup.analyse_with_fallback(s1, None, MONTHS, OracleDetector(), scan="normal")
    assert result.detector == "oracle"
    assert [c.new_ha for c in result.month_changes[1:]] == [0.0, 0.0, 2.25, 0.0, 0.0]
    assert result.verdict.buildup_months == [date(2021, 4, 1)]
    assert result.zones[0].first == date(2021, 4, 1)
