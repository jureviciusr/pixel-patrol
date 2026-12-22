from datetime import date

import numpy as np

from pixel_patrol.analysis.airfield import (
    AirfieldParams,
    activity_by_window,
    compare_periods,
    detect_objects,
    summary_text,
)
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.data.timeline import TimeWindow
from tests.synthetic import every

H, W = 60, 120
DATES = every(3, date(2026, 1, 1), 24)


def airfield_radar(plane_dates=None, seed=0) -> ImageStack:
    """Radar stack of a dark concrete apron (rows 20-40, cols 10-110) in grass.

    A 'plane' (2x3 px, +22 dB) is there on ``plane_dates``, another object on every date.
    """
    rng = np.random.default_rng(seed)
    db = np.full((len(DATES), H, W), -10.0)
    db[:, 20:40, 10:110] = -20.0
    db += rng.normal(0, 1.0, db.shape)
    for index in plane_dates if plane_dates is not None else range(len(DATES)):
        db[index, 29:31, 50:53] = 2.0
    db[:, 30:32, 90:92] = 3.0
    vv = 10 ** (db / 10)
    data = np.stack([vv, vv / 5], -1).astype(np.float32)
    return ImageStack(data, DATES, ["VV", "VH"], np.arange(W) * 10.0, -np.arange(H) * 10.0, None)


def nearest_spot(result, row, col):
    return min(result.spots, key=lambda s: abs(s.row - row) + abs(s.col - col))


def test_radar_finds_parked_objects():
    result = detect_objects(None, airfield_radar(plane_dates=list(range(0, 24, 2))))
    assert result.apron[30, 60] and not result.apron[5, 5]
    parked, visiting = nearest_spot(result, 30.5, 90.5), nearest_spot(result, 29.5, 51)
    assert parked.occupancy > 0.9 and parked.kind == "long-term"
    assert 0.4 <= visiting.occupancy <= 0.6
    assert all(20 <= d.row <= 40 for d in result.detections)  # nothing on grass
    activity = activity_by_window(result, date(2026, 3, 13), [1, 2])
    assert activity[0].s1_dates <= activity[1].s1_dates
    text = summary_text(result, TimeWindow(DATES[0], DATES[-1]), activity)
    assert "Parking positions with objects" in text


def test_compare_periods_finds_new_position():
    before = detect_objects(None, airfield_radar(plane_dates=[]))
    after = detect_objects(None, airfield_radar(seed=1))
    comparison = compare_periods(before, after)
    assert len(comparison.spots_only_after) >= 1 and comparison.spots_in_both >= 1


def test_high_sensitivity_lowers_thresholds():
    high = AirfieldParams.for_sensitivity("high")
    assert high.s1_contrast_db < AirfieldParams().s1_contrast_db


def test_result_serialises():
    result = detect_objects(None, airfield_radar())
    data = result.to_dict()
    assert data["spots"] and data["per_date"]["S1"]
