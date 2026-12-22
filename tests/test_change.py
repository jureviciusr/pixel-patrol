from datetime import date

import numpy as np
import pytest

from pixel_patrol.analysis import radar
from pixel_patrol.analysis.change import (
    ChangeDetector,
    RadarDifferenceDetector,
    load_detector,
    noise_change,
    noise_floor_ha,
)
from tests.synthetic import every, radar_stack

DATES = every(4, date(2022, 2, 1), 8)


def test_track_and_interleaved_halves():
    assert radar.track_of(date(2022, 1, 1)) == radar.track_of(date(2022, 1, 7))
    stack = radar_stack(every(3, date(2022, 1, 1), 10))
    first, second = radar.interleaved_halves(stack)
    assert len(first.dates) + len(second.dates) == 10
    assert {radar.track_of(d) for d in first.dates} == {radar.track_of(d) for d in second.dates}
    assert radar.interleaved_halves(stack.select([0, 1, 2])) is None


def test_classic_detector_finds_new_object_above_noise():
    detector = RadarDifferenceDetector()
    before = radar_stack(DATES, shape=(80, 80), speckle_db=2.5, seed=1)
    new_object = (lambda day: 8.0, slice(40, 48), slice(40, 50))
    after = radar_stack(DATES, shape=(80, 80), speckle_db=2.5, seed=2, effects=[new_object])
    valid = radar.footprint([before, after], detector.border_px)
    change = detector.compare(before, after, valid)
    threshold = detector.threshold("normal")
    noise = noise_floor_ha(noise_change(detector, before), threshold, 0.01)

    new = radar.clusters_at_least(change.increased(threshold), max(noise, 0.3), 0.01)
    rows, cols = np.nonzero(new)
    assert new.sum() > 40
    # The 3x3 speckle filter spreads the change by one pixel around the 8 x 10 px object.
    assert rows.min() >= 39 and rows.max() <= 48 and cols.min() >= 39 and cols.max() <= 50
    assert not radar.clusters_at_least(change.decreased(threshold), max(noise, 0.3), 0.01).any()
    assert change.vh_db[44, 45] > 6


def test_thresholds_and_loading():
    detector = load_detector("classic")
    assert isinstance(detector, RadarDifferenceDetector)
    assert detector.threshold("high") < detector.threshold("normal")
    assert detector.border_px == 15
    with pytest.raises(ValueError, match="Unknown model"):
        load_detector("no-such-model.pt")


def test_classic_detector_satisfies_the_protocol():
    detector: ChangeDetector = RadarDifferenceDetector()
    assert detector.name == "classic" and detector.unit == "dB"
