from datetime import date, timedelta

import numpy as np

from pixel_patrol.analysis.objects import compare_periods, detect_objects, window_stats
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.data.timeline import TimeWindow
from pixel_patrol.pipeline import resolve_reference

H, W = 60, 120


def _s1(n=24, plane_dates=None, seed=0):
    """Dark concrete apron (rows 20-40, cols 10-110) in grass; a 'plane' (2x3 px, +15 dB)."""
    rng = np.random.default_rng(seed)
    dates = [date(2026, 1, 1) + timedelta(days=3 * i) for i in range(n)]
    db = np.full((n, H, W), -10.0)
    db[:, 20:40, 10:110] = -20.0
    db += rng.normal(0, 1.0, db.shape)
    for t in plane_dates if plane_dates is not None else range(n):
        db[t, 29:31, 50:53] = 2.0
    db[:, 30:32, 90:92] = 3.0  # parked on every date
    vv = 10 ** (db / 10)
    data = np.stack([vv, vv / 5], -1).astype(np.float32)
    return ImageStack(data, dates, ["VV", "VH"], np.arange(W) * 10.0, -np.arange(H) * 10.0, None)


def test_s1_finds_parked_objects():
    plane_dates = list(range(0, 24, 2))  # present on half of the dates
    res = detect_objects(None, _s1(plane_dates=plane_dates))
    assert res.apron[30, 60] and not res.apron[5, 5]
    by_spot = {(round(s["row"]), round(s["col"])): s for s in res.spots}
    perm = min(by_spot.items(), key=lambda kv: abs(kv[0][0] - 30.5) + abs(kv[0][1] - 90.5))[1]
    mov = min(by_spot.items(), key=lambda kv: abs(kv[0][0] - 29.5) + abs(kv[0][1] - 51))[1]
    assert perm["occupancy"] > 0.9 and perm["kind"] == "long-term"
    assert 0.4 <= mov["occupancy"] <= 0.6
    # no false alarms on grass / empty concrete
    assert all(20 <= d.row <= 40 for d in res.detections)
    stats = window_stats(res, date(2026, 3, 13), [1, 2])
    assert stats[0]["S1_dates"] <= stats[1]["S1_dates"]


def test_compare_periods_new_position():
    a = detect_objects(None, _s1(plane_dates=[]))
    b = detect_objects(None, _s1(seed=1))
    c = compare_periods(a, b)
    assert len(c["spots_only_after"]) >= 1 and c["spots_both"] >= 1


def test_resolve_reference():
    w = TimeWindow(date(2026, 9, 20), date(2026, 12, 20))
    assert resolve_reference(w, "2021") == TimeWindow(date(2021, 9, 20), date(2021, 12, 20))
    assert resolve_reference(w, "1y").start == date(2025, 9, 20)
    assert resolve_reference(w, None) is None
