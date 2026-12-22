"""Request models for the web API, plus their translation into pipeline calls.

Everything the browser sends is structured (dates, months, years) and validated here, so the
frontend never builds the CLI-style spec strings ('2024-01-01..2024-03-31', '2021', ...). That
keeps the logic in one place and easy to unit-test.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from typing import Annotated, Literal

from dateutil.relativedelta import relativedelta
from pydantic import BaseModel, Field, field_validator, model_validator

# Sentinel-1A has been operational since Oct 2014, Sentinel-2A since June 2015.
MIN_DATE = date(2015, 7, 1)
MAX_AREA_KM2 = 250.0  # openEO sync requests get slow/fail beyond this; override in create_app
MIN_AREA_KM2 = 0.01
MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _check_date(d: date, today: date | None = None) -> date:
    today = today or date.today()
    if d < MIN_DATE:
        raise ValueError(f"{d} is before Sentinel data is available ({MIN_DATE})")
    if d > today:
        raise ValueError(f"{d} is in the future")
    return d


class DateRange(BaseModel):
    start: date
    end: date

    @model_validator(mode="after")
    def _order(self) -> DateRange:
        _check_date(self.start)
        _check_date(self.end)
        if self.start >= self.end:
            raise ValueError("start must be before end")
        return self

    def spec(self) -> str:
        return f"{self.start}..{self.end}"


class Reference(BaseModel):
    """What to compare the monitored period with."""

    kind: Literal["none", "year", "years_ago", "range"] = "none"
    year: int | None = None         # kind=year: same calendar period in that year
    years: int | None = None        # kind=years_ago: same period N years earlier
    range: DateRange | None = None  # kind=range: explicit dates

    @model_validator(mode="after")
    def _fields(self) -> Reference:
        field = {"year": "year", "years_ago": "years", "range": "range"}.get(self.kind)
        if field and getattr(self, field) is None:
            raise ValueError(f"reference kind={self.kind!r} needs the {field!r} field")
        if self.kind == "years_ago" and not 1 <= self.years <= 10:
            raise ValueError("years must be between 1 and 10")
        return self

    def spec(self, period: DateRange) -> str | None:
        if self.kind == "none":
            return None
        if self.kind == "year":
            if self.year >= period.end.year or self.year < MIN_DATE.year:
                raise ValueError(f"reference year must be between {MIN_DATE.year} and {period.end.year - 1}")
            return str(self.year)
        if self.kind == "years_ago":
            d = relativedelta(years=self.years)
            return DateRange(start=period.start - d, end=period.end - d).spec()
        return self.range.spec()


class Period(BaseModel):
    """One period for a site comparison: a calendar month, a calendar year, or a date range."""

    kind: Literal["month", "year", "range"]
    month: str | None = None  # YYYY-MM
    year: int | None = None
    range: DateRange | None = None

    @model_validator(mode="after")
    def _fields(self) -> Period:
        if self.kind == "month":
            if not self.month or not MONTH_RE.match(self.month):
                raise ValueError("month must look like YYYY-MM")
            _check_date(date.fromisoformat(self.month + "-01"))
        elif self.kind == "year":
            if self.year is None or not MIN_DATE.year <= self.year <= date.today().year:
                raise ValueError(f"year must be between {MIN_DATE.year} and {date.today().year}")
        elif self.range is None:
            raise ValueError("range is required")
        return self

    def spec(self) -> str:
        return {"month": lambda: self.month, "year": lambda: str(self.year),
                "range": lambda: self.range.spec()}[self.kind]()


class PatrolParams(BaseModel):
    mode: Literal["patrol"] = "patrol"
    period: DateRange
    reference: Reference = Field(default_factory=Reference)
    use_s1: bool = True


class CompareParams(BaseModel):
    mode: Literal["compare"] = "compare"
    periods: list[Period] = Field(min_length=2, max_length=6)


class BuildupParams(BaseModel):
    mode: Literal["buildup"] = "buildup"
    from_month: str
    to_month: str
    # previous_month: month after month from from_month; first_month: each month vs. from_month;
    # previous_year: each month vs. the same month a year earlier.
    baseline: Literal["previous_month", "first_month", "previous_year"] = "previous_month"
    fallback: bool = True  # nothing found -> rescan with high sensitivity

    @field_validator("from_month", "to_month")
    @classmethod
    def _month(cls, v: str) -> str:
        if not MONTH_RE.match(v):
            raise ValueError("must look like YYYY-MM")
        _check_date(date.fromisoformat(v + "-01"))
        return v

    @model_validator(mode="after")
    def _order(self) -> BuildupParams:
        if self.from_month > self.to_month:
            raise ValueError("from_month must not be after to_month")
        if self.baseline == "previous_year":  # the year before must have data too
            _check_date(date.fromisoformat(self.from_month + "-01") - relativedelta(years=1))
        elif self.from_month == self.to_month:
            raise ValueError("pick at least two months: the first month is the baseline")
        a, b = (date.fromisoformat(m + "-01") for m in (self.from_month, self.to_month))
        if (b.year - a.year) * 12 + b.month - a.month >= 36:
            raise ValueError("build-up checks are limited to 36 months")
        return self


class AnalyzeParams(BaseModel):
    mode: Literal["analyze"] = "analyze"
    period: DateRange
    comparison: Literal["auto", "split", "year_over_year"] = "auto"
    model: Literal["baseline", "tessera"] = "baseline"


Params = Annotated[PatrolParams | CompareParams | BuildupParams | AnalyzeParams,
                   Field(discriminator="mode")]


class JobRequest(BaseModel):
    aoi: dict                                   # GeoJSON Feature / FeatureCollection / Polygon
    name: str | None = Field(None, max_length=60)
    params: Params

    @field_validator("name")
    @classmethod
    def _name(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        s = re.sub(r"[^a-z0-9]+", "-", v.strip().lower()).strip("-")
        if not s:
            raise ValueError("name must contain letters or digits")
        return s


# ---------------------------------------------------------------------- translation

def aoi_name(req: JobRequest, geom) -> str:
    """Directory name for this AOI. Includes a geometry hash because download caches are keyed
    on the name: re-drawing a different polygon under the same name must not reuse old data."""
    digest = hashlib.sha1(json.dumps(_rounded(geom.__geo_interface__)).encode()).hexdigest()[:6]
    if req.name:
        return f"{req.name}_{digest}"
    c = geom.centroid
    return f"area_{c.y:.4f}_{c.x:.4f}".replace(".", "p").replace("-", "m") + f"_{digest}"


def _rounded(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, (list, tuple)):
        return [_rounded(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _rounded(v) for k, v in sorted(obj.items())}
    return obj


def settings_overrides(params) -> dict:
    """Options the pipeline reads from Settings rather than from arguments."""
    if params.mode == "analyze":
        return {"comparison": params.comparison, "model": {"name": params.model}}
    return {}


def pipeline_call(params) -> tuple[str, dict]:
    """(pipeline function name, keyword args excluding geojson/settings)."""
    if params.mode == "patrol":
        return "patrol", {"since": params.period.spec(),
                          "reference": params.reference.spec(params.period),
                          "use_s1": params.use_s1}
    if params.mode == "compare":
        specs = [p.spec() for p in params.periods]
        if len(set(specs)) != len(specs):
            raise ValueError("periods must be distinct")
        return "compare_site", {"periods": specs}
    if params.mode == "buildup":
        return "buildup", {"start": params.from_month, "end": params.to_month,
                           "baseline": params.baseline, "fallback": params.fallback}
    return "run", {"lookback": params.period.spec()}


def describe(params) -> list[str]:
    """Human-readable plan lines shown in the UI before a run starts."""
    from pixel_patrol.data.timeline import parse_lookback
    from pixel_patrol.pipeline import parse_period, resolve_reference

    fn, kw = pipeline_call(params)
    if fn == "patrol":
        w = parse_lookback(kw["since"])
        lines = [f"Monitor {w.start} → {w.end} ({(w.end - w.start).days} days)"]
        ref = resolve_reference(w, kw["reference"])
        lines.append(f"Compare with {ref.start} → {ref.end}" if ref else "No reference period")
        lines.append("Sensors: Sentinel-2" + (" + Sentinel-1 radar" if kw["use_s1"] else " only"))
        return lines
    if fn == "compare_site":
        return [f"Period {i + 1}: {(w := parse_period(s)).start} → {w.end}"
                for i, s in enumerate(kw["periods"])]
    if fn == "buildup":
        a, b = (date.fromisoformat(m + "-01") for m in (kw["start"], kw["end"]))
        n = (b.year - a.year) * 12 + b.month - a.month + 1
        how = {"previous_month": f"Month after month: {kw['start']} is the baseline, then each month "
                                 "vs. the one before",
               "first_month": f"Each month vs. {kw['start']} (cumulative change)",
               "previous_year": "Each month vs. the same month one year earlier"}[kw["baseline"]]
        first = a - relativedelta(years=1) if kw["baseline"] == "previous_year" else a
        lines = [f"{n} month(s) {kw['start']} → {kw['end']}", how,
                 f"Downloads {first:%Y-%m} → {kw['end']}, with 300 m of surroundings for context"]
        if kw["fallback"]:
            lines.append("If nothing is found: rescan with high sensitivity"
                         + (" (also cumulative)" if kw["baseline"] == "previous_month" else ""))
        return lines
    w = parse_lookback(kw["lookback"])
    return [f"Window {w.start} → {w.end}", f"Comparison: {params.comparison}, model: {params.model}"]
