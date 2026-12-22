"""Structured UI inputs -> pipeline calls."""

from datetime import date

import pytest
from pydantic import ValidationError

from pixel_patrol.web.schemas import JobRequest, aoi_name, describe, pipeline_call

from .conftest import SQUARE


def req(params, name=None):
    return JobRequest(aoi=SQUARE, name=name, params=params)


def test_patrol_reference_years_ago():
    r = req({"mode": "patrol", "period": {"start": "2024-01-01", "end": "2024-03-31"},
             "reference": {"kind": "years_ago", "years": 2}})
    fn, kw = pipeline_call(r.params)
    assert fn == "patrol"
    assert kw == {"since": "2024-01-01..2024-03-31", "reference": "2022-01-01..2022-03-31", "use_s1": True}


@pytest.mark.parametrize("ref,expected", [
    ({"kind": "none"}, None),
    ({"kind": "year", "year": 2021}, "2021"),
    ({"kind": "range", "range": {"start": "2020-05-01", "end": "2020-06-01"}}, "2020-05-01..2020-06-01"),
])
def test_patrol_reference_kinds(ref, expected):
    r = req({"mode": "patrol", "period": {"start": "2024-01-01", "end": "2024-03-31"}, "reference": ref})
    assert pipeline_call(r.params)[1]["reference"] == expected


def test_patrol_reference_year_must_be_earlier():
    r = req({"mode": "patrol", "period": {"start": "2024-01-01", "end": "2024-03-31"},
             "reference": {"kind": "year", "year": 2024}})
    with pytest.raises(ValueError, match="reference year"):
        pipeline_call(r.params)


def test_compare_periods():
    r = req({"mode": "compare", "periods": [
        {"kind": "month", "month": "2021-02"}, {"kind": "year", "year": 2022},
        {"kind": "range", "range": {"start": "2023-01-01", "end": "2023-02-15"}}]})
    assert pipeline_call(r.params) == ("compare_site", {"periods": ["2021-02", "2022", "2023-01-01..2023-02-15"]})
    assert describe(r.params)[0] == "Period 1: 2021-02-01 → 2021-02-28"


def test_compare_needs_two_distinct_periods():
    with pytest.raises(ValidationError):
        req({"mode": "compare", "periods": [{"kind": "month", "month": "2021-02"}]})
    r = req({"mode": "compare", "periods": [{"kind": "month", "month": "2021-02"}] * 2})
    with pytest.raises(ValueError, match="distinct"):
        pipeline_call(r.params)


def test_buildup():
    r = req({"mode": "buildup", "from_month": "2021-01", "to_month": "2022-02"})
    assert pipeline_call(r.params) == ("buildup", {"start": "2021-01", "end": "2022-02",
                                                   "baseline": "previous_month", "fallback": True})
    plan = describe(r.params)
    assert plan[0].startswith("14 month(s)") and "2021-01 is the baseline" in plan[1]
    assert plan[2].startswith("Downloads 2021-01")
    r = req({"mode": "buildup", "from_month": "2021-01", "to_month": "2022-02", "baseline": "previous_year"})
    assert describe(r.params)[2].startswith("Downloads 2020-01")


@pytest.mark.parametrize("params,msg", [
    ({"mode": "buildup", "from_month": "2022-03", "to_month": "2022-01"}, "after"),
    ({"mode": "buildup", "from_month": "2019-01", "to_month": "2022-12"}, "36 months"),
    ({"mode": "buildup", "from_month": "2016-01", "to_month": "2016-02", "baseline": "previous_year"},
     "before Sentinel"),
    ({"mode": "buildup", "from_month": "2022-01", "to_month": "2022-01"}, "at least two months"),
    ({"mode": "buildup", "from_month": "2022-13", "to_month": "2022-02"}, "YYYY-MM"),
    ({"mode": "patrol", "period": {"start": "2024-03-01", "end": "2024-01-01"}}, "before end"),
    ({"mode": "patrol", "period": {"start": "2024-03-01", "end": "2999-01-01"}}, "future"),
    ({"mode": "patrol", "period": {"start": "2024-01-01", "end": "2024-02-01"},
      "reference": {"kind": "years_ago"}}, "years"),
    ({"mode": "nope"}, "mode"),
])
def test_invalid_params(params, msg):
    with pytest.raises(ValidationError, match=msg):
        req(params)


def test_analyze():
    r = req({"mode": "analyze", "period": {"start": "2024-01-01", "end": "2024-06-30"}})
    assert pipeline_call(r.params) == ("run", {"lookback": "2024-01-01..2024-06-30"})


def test_name_slug_and_geometry_hash():
    from shapely.geometry import shape

    g = shape(SQUARE["geometry"])
    r = req({"mode": "buildup", "from_month": "2021-01", "to_month": "2021-02"}, name="  My Air Base! ")
    assert r.name == "my-air-base"
    n1 = aoi_name(r, g)
    assert n1.startswith("my-air-base_") and n1 == aoi_name(r, g)
    assert aoi_name(r, g.buffer(0.001)) != n1  # different polygon -> different cache dir
    anon = aoi_name(req(r.params), g)
    assert anon.startswith("area_54p6800_25p2650_")


def test_today_is_allowed():
    r = req({"mode": "patrol", "period": {"start": "2024-01-01", "end": str(date.today())}})
    assert pipeline_call(r.params)[1]["since"].endswith(str(date.today()))
