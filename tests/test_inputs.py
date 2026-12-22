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


def test_previous_year():
    tw = parse_lookback("last month", end=END).previous_year()
    assert (tw.start, tw.end) == (date(2024, 5, 30), date(2024, 6, 30))


def test_credentials_file(tmp_path):
    from pixel_patrol.config import OpenEOConfig

    f = tmp_path / "openeo.cred"
    f.write_text("client id: sh-abc\nclient secret: s3cr3t\n")
    cfg = OpenEOConfig()
    cfg.apply_credentials_file(f)
    assert (cfg.client_id, cfg.client_secret) == ("sh-abc", "s3cr3t")


def test_image_stack_subset_and_composite():
    import xarray as xr

    from pixel_patrol.data.stack import ImageStack
    from pixel_patrol.data.timeline import TimeWindow

    t = np.array(["2025-01-05", "2025-03-01", "2025-06-01"], dtype="datetime64[ns]")
    arr = np.ones((3, 4, 5), np.float32) * np.array([100, 200, 300])[:, None, None]
    arr[1, 0, 0] = np.nan
    ds = xr.Dataset({b: (("t", "y", "x"), arr) for b in ["B02", "B03"]},
                    coords={"t": t, "y": np.arange(4) * -10.0, "x": np.arange(5) * 10.0})
    s = ImageStack.from_dataset(ds, ["B02", "B03"])
    assert s.data.shape == (3, 4, 5, 2) and s.pixel_area_ha == pytest.approx(0.01)
    assert not s.valid[1, 0, 0]
    sub = s.subset(TimeWindow(date(2025, 1, 1), date(2025, 3, 31)))
    assert len(sub.dates) == 2
    assert sub.composite()[0, 0, 0] == 100 and sub.composite()[0, 1, 1] == 150
