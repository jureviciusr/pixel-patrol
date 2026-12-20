from datetime import date
from pathlib import Path

import numpy as np
import pytest

from pixel_patrol.analysis.change import compare
from pixel_patrol.data.aoi import load_aoi
from pixel_patrol.data.timeline import parse_lookback
from pixel_patrol.models.baseline import SpectralIndexModel

EXAMPLE = Path(__file__).parents[1] / "examples" / "aoi.geojson"
END = date(2025, 6, 30)


def test_load_aoi():
    aoi = load_aoi(EXAMPLE)
    assert aoi.bbox["west"] == pytest.approx(25.25)
    assert 5 < aoi.approx_area_km2 < 20


def test_rejects_point():
    with pytest.raises(ValueError):
        load_aoi({"type": "Point", "coordinates": [0, 0]})


@pytest.mark.parametrize("spec,start", [
    ("last week", date(2025, 6, 23)),
    ("last month", date(2025, 5, 30)),
    ("last year", date(2024, 6, 30)),
    ("10d", date(2025, 6, 20)),
    ("3m", date(2025, 3, 30)),
])
def test_lookback(spec, start):
    assert parse_lookback(spec, end=END).start == start


def test_range_and_extent():
    tw = parse_lookback("2024-01-01..2024-12-31")
    assert tw.extent == ["2024-01-01", "2025-01-01"]
    b, a = tw.split()
    assert b.start == tw.start and a.end == tw.end and b.end < a.start


def test_baseline_change():
    bands = ["B03", "B04", "B08", "B11"]
    veg = np.array([500, 400, 4000, 1500], np.float32)[:, None, None] * np.ones((4, 8, 8))
    built = np.array([1200, 1300, 1500, 2500], np.float32)[:, None, None] * np.ones((4, 8, 8))
    after = veg.copy()
    after[:, :4] = built[:, :4]
    m = SpectralIndexModel()
    report, _ = compare(m, m.segment(veg, bands), m.segment(after, bands))
    assert report.changed_fraction == pytest.approx(0.5)
    assert "vegetation->built_up" in report.transitions_ha
