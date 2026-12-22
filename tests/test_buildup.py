from datetime import date, timedelta

import numpy as np
import pytest

from pixel_patrol.analysis import buildup as bu
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.pipeline import quarters_covering

H = W = 70


def _s1(seed=0, objects=None):
    """2020-01..2021-06 every 5 days. objects: [(first_day, last_day, rows, cols)] at +9 dB.
    Default: equipment (2.6 ha) parked Mar..May 2021."""
    rng = np.random.default_rng(seed)
    dates = [date(2020, 1, 1) + timedelta(days=5 * i) for i in range(110)]
    db = -15 + rng.normal(0, 2.0, (len(dates), H, W))
    objects = objects or [(date(2021, 3, 1), date(2021, 5, 31), slice(27, 43), slice(27, 43))]
    for t, d in enumerate(dates):
        for a, b, rows, cols in objects:
            if a <= d <= b:
                db[t, rows, cols] += 9
    vv = 10 ** (db / 10)
    return ImageStack(np.stack([vv, vv / 5], -1).astype(np.float32), dates, ["VV", "VH"],
                      np.arange(W) * 10.0, -np.arange(H) * 10.0, None)


def test_buildup_detected_and_timed():
    months = bu.month_windows("2021-01", "2021-06")
    res = bu.analyse(_s1(), None, months, lambda r, c: (0.0, 0.0), baseline="previous_year")
    assert res.verdict["buildup"]
    assert res.verdict["buildup_months"] == ["2021-03", "2021-04", "2021-05"]
    z = next(r for r in res.zone_rows if r["kind"] == "more")
    assert z["first"] == "Mar 2021" and z["last"] == "May 2021" and not z["still_there_at_end"]


def test_quarters_covering():
    q = quarters_covering(date(2020, 2, 1), date(2020, 8, 1))
    assert [w.start.month for w in q] == [1, 4, 7] and q[-1].end == date(2020, 9, 30)


LL = lambda r, c: (0.0, 0.0)
END = date(2021, 6, 30)


def test_reference_windows():
    m = bu.month_windows("2021-01", "2021-03")
    assert bu.reference_windows(m, "previous_month") == [None, m[0], m[1]]
    assert bu.reference_windows(m, "first_month") == [None, m[0], m[0]]
    assert bu.reference_windows(m, "previous_year")[0].start == date(2020, 1, 1)
    assert bu.data_start(m, "previous_month") == date(2021, 1, 1)


def test_month_to_month_gradual_buildup():
    """More equipment arrives every month Mar..May: each month adds new area vs. the previous."""
    objs = [(date(2021, 3, 1), END, slice(16, 34), slice(16, 34)),  # 3.2 ha each, inside the
            (date(2021, 4, 1), END, slice(16, 34), slice(36, 54)),  # 150 m filter border
            (date(2021, 5, 1), END, slice(36, 54), slice(16, 34))]
    res = bu.analyse(_s1(objects=objs), None, bu.month_windows("2021-01", "2021-06"), LL)
    assert res.sar[0].get("baseline")
    assert [x["new_ha"] > 2 for x in res.sar[1:]] == [False, True, True, True, False]
    assert res.verdict["buildup"] and res.verdict["buildup_months"] == ["2021-03", "2021-04", "2021-05"]


def test_month_to_month_arrival_that_stays():
    objs = [(date(2021, 3, 1), END, slice(27, 43), slice(27, 43))]
    res = bu.analyse(_s1(objects=objs), None, bu.month_windows("2021-01", "2021-06"), LL)
    assert res.verdict["buildup"] and res.verdict["buildup_months"] == ["2021-03"]


def test_month_to_month_visit_is_not_buildup():
    """Appears in March, gone in April: reversed the next month -> no build-up."""
    objs = [(date(2021, 3, 1), date(2021, 3, 31), slice(27, 43), slice(27, 43))]
    res = bu.analyse(_s1(objects=objs), None, bu.month_windows("2021-01", "2021-06"), LL)
    assert res.sar[2]["new_ha"] > 2 and res.sar[3]["removed_ha"] > 2
    assert not res.verdict["buildup"]


def test_first_month_baseline_is_cumulative():
    res = bu.analyse(_s1(), None, bu.month_windows("2021-01", "2021-06"), LL, baseline="first_month")
    assert [round(x["new_ha"] or 0) > 2 for x in res.sar] == [False, False, True, True, True, False]


def test_region_restricts_reporting_and_small_aoi_works():
    """Object in a small AOI (2.6 ha inside a 4.4 ha AOI) surrounded by context data."""
    region = np.zeros((H, W), bool)
    region[25:46, 25:46] = True
    res = bu.analyse(_s1(objects=[(date(2021, 3, 1), END, slice(27, 43), slice(27, 43)),
                                  (date(2021, 3, 1), END, slice(2, 18), slice(50, 66))]),  # outside
                     None, bu.month_windows("2021-01", "2021-06"), LL, region=region)
    assert 2.0 < res.sar[2]["new_ha"] <= region.sum() * 0.01
    assert res.verdict["buildup"]
    zone = next(r for r in res.zone_rows if r["kind"] == "more")
    assert zone["_mask"][region].sum() == zone["_mask"].sum()  # nothing reported outside the AOI


def test_aoi_buffer_and_raster_mask():
    from pixel_patrol.data.aoi import load_aoi

    aoi = load_aoi({"type": "Polygon", "coordinates": [[[21.120, 55.540], [21.122, 55.540],
                                                         [21.122, 55.542], [21.120, 55.542], [21.120, 55.540]]]})
    big = aoi.buffered(300)
    assert big.name == "aoi_ctx300" and big.geometry.contains(aoi.geometry)
    w, s, e, n = big.geometry.bounds
    assert 0.005 < (n - s) - 0.002 < 0.006  # 2 x 300 m of latitude ~ 0.0054 deg
    xs, ys = np.linspace(w, e, 60), np.linspace(n, s, 60)
    m = aoi.raster_mask(xs, ys, "EPSG:4326")
    assert m.shape == (60, 60) and 0 < m.sum() < 60 * 60 / 4


def _s1_custom(effect, seed=3):
    """2021-01..2021-06 every 3 days; effect(date) -> dB added to rows/cols 30:40 (1 ha)."""
    rng = np.random.default_rng(seed)
    dates = [date(2021, 1, 1) + timedelta(days=3 * i) for i in range(60)]
    db = -15 + rng.normal(0, 2.0, (len(dates), H, W))
    for t, d in enumerate(dates):
        db[t, 30:40, 30:40] += effect(d)
    vv = 10 ** (db / 10)
    return ImageStack(np.stack([vv, vv / 5], -1).astype(np.float32), dates, ["VV", "VH"],
                      np.arange(W) * 10.0, -np.arange(H) * 10.0, None)


def _region():
    r = np.zeros((H, W), bool)
    r[20:50, 20:50] = True
    return r


MONTHS = bu.month_windows("2021-01", "2021-06")


def test_fallback_not_needed_when_normal_scan_finds_something():
    s1 = _s1_custom(lambda d: 9.0 if d >= date(2021, 3, 1) else 0.0)
    res, scans = bu.analyse_with_fallback(s1, None, MONTHS, LL, region=_region())
    assert [s["sensitivity"] for s in scans] == ["normal"] and not res.verdict.get("fallback")


def test_fallback_finds_weak_change():
    """+3.5 dB on 1 ha from March: below the normal 4 dB threshold."""
    s1 = _s1_custom(lambda d: 3.5 if d >= date(2021, 3, 1) else 0.0)
    res, scans = bu.analyse_with_fallback(s1, None, MONTHS, LL, region=_region())
    assert not scans[0]["found"] and scans[-1]["found"] and scans[-1]["sensitivity"] == "high"
    assert res.verdict["fallback"] and res.verdict["headline"].startswith("LOW-CONFIDENCE")


def test_fallback_cumulative_finds_slow_change():
    """+1.2 dB per month: never 3 dB month-to-month, ~6 dB by June vs. January."""
    s1 = _s1_custom(lambda d: 1.2 * (d.month - 1))
    res, scans = bu.analyse_with_fallback(s1, None, MONTHS, LL, region=_region())
    assert [(s["baseline"], s["found"]) for s in scans] == [
        ("previous_month", False), ("previous_month", False), ("first_month", True)]
    assert res.baseline == "first_month" and res.verdict["fallback"]


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_fallback_stays_quiet_on_pure_noise(seed):
    """No false alarms from speckle alone, even at high sensitivity."""
    res, scans = bu.analyse_with_fallback(_s1_custom(lambda d: 0.0, seed=seed), None, MONTHS, LL,
                                          region=_region())
    assert len(scans) == 3 and not any(s["found"] for s in scans)
    assert not res.verdict.get("fallback")


def test_no_fallback_option():
    s1 = _s1_custom(lambda d: 3.5 if d >= date(2021, 3, 1) else 0.0)
    _res, scans = bu.analyse_with_fallback(s1, None, MONTHS, LL, region=_region(), fallback=False)
    assert len(scans) == 1
