"""Large objects (e.g. parked aircraft) on airfield hard surfaces, date by date.

1. **Apron mask.** The airfield's hard surfaces (runways, taxiways, aprons) have little
   vegetation in Sentinel-2 *and* are dark in Sentinel-1, because smooth concrete reflects
   radar away from the sensor. Only the main airfield is kept, and plane-sized holes are
   filled (an aircraft parked in one spot all the time is "not concrete" in the median).
2. **Objects per date.** Compact blobs on the apron that stand out from that date's apron:

   * Sentinel-1: VV backscatter far above the apron level. Metal airframes are strong
     corner reflectors (typically -5 to +10 dB, against about -20 dB for concrete).
     Works through clouds.
   * Sentinel-2: much brighter or darker than the apron (white or grey airframes,
     shadows) *and* than the pixel's own median over time, so runway paint is ignored.

3. **Parking positions.** Detections of all dates are grouped into spots. A spot's
   occupancy (share of dates with an object) separates long-term parked objects from
   arrivals and departures. Spots seen by both sensors within a few days are "confirmed".

At 10 m per pixel a large aircraft covers 3 to 7 pixels: enough to say "something large
and metallic is parked here", not to identify it. A trained object detector can later
replace :func:`detect_s1` and :func:`detect_s2`.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
from dateutil.relativedelta import relativedelta
from scipy import ndimage

from pixel_patrol.analysis import radar
from pixel_patrol.analysis.change import Sensitivity
from pixel_patrol.data.stack import ImageStack, nanmedian
from pixel_patrol.data.timeline import TimeWindow

log = logging.getLogger(__name__)

Sensor = Literal["S1", "S2"]
SENSORS: tuple[Sensor, ...] = ("S1", "S2")
BRIGHTNESS_BANDS = ("B02", "B03", "B04", "B08")
PIXEL_SIZE_M = 10.0
MAD_TO_SIGMA = 1.4826  # median absolute deviation to standard deviation (normal noise)


@dataclass(frozen=True)
class AirfieldParams:
    """Thresholds of the airfield object detection.

    Attributes:
        apron_max_ndvi: Hard surfaces have less vegetation than this.
        apron_max_db: Hard surfaces are darker than this in median radar VV (about -20 dB).
        apron_min_share: Keep surface patches of at least this share of the largest one.
        max_hole_px: Fill holes in the apron up to this size (1.5 ha: parked aircraft).
        edge_px: Also search this far outside the apron, for aircraft parked at its edge ...
        edge_min_share: ... where at least this share of the 70 x 70 m surroundings is apron.
        noisy_factor: A date with this many times the median detections is "noisy".
        min_px: Smallest object (200 m²).
        max_px: Largest object (1 ha).
        max_extent_px: Longest object side (120 m).
        s1_contrast_db: Radar: object is this much brighter than the apron of that date ...
        s1_min_db: ... and brighter than this in absolute terms.
        s2_k: Optical: robust z-score against the apron brightness of that date ...
        s2_abs_dn: ... and at least this much reflectance difference.
        s2_min_clear: Use optical dates with at least this share of the apron cloud-free.
        s2_min_dates: Optical needs this many clear dates to know the usual look of each
            pixel; otherwise runway paint would look like objects.
        s2_time_z: Robust z-score against the pixel's own median over time.
        spot_radius_px: Detections this close belong to the same parking position.
        long_term_occupancy: Occupied on at least this share of dates: "long-term".
        match_days: Radar and optical detections this close in time ...
        match_px: ... and space confirm each other.
    """

    apron_max_ndvi: float = 0.3
    apron_max_db: float = -13.0
    apron_min_share: float = 0.05
    max_hole_px: int = 150
    edge_px: int = 2
    edge_min_share: float = 0.5
    noisy_factor: float = 2.5
    min_px: int = 2
    max_px: int = 100
    max_extent_px: int = 12
    s1_contrast_db: float = 10.0
    s1_min_db: float = -8.0
    s2_k: float = 6.0
    s2_abs_dn: float = 600.0
    s2_min_clear: float = 0.8
    s2_min_dates: int = 5
    s2_time_z: float = 3.0
    spot_radius_px: int = 1
    long_term_occupancy: float = 0.5
    match_days: int = 3
    match_px: float = 3.0

    @classmethod
    def for_sensitivity(cls, sensitivity: Sensitivity) -> AirfieldParams:
        """Default thresholds, or lower contrast thresholds for high sensitivity."""
        if sensitivity == "high":
            return cls(s1_contrast_db=8.0, s2_k=5.0)
        return cls()


@dataclass
class Detection:
    """One object seen by one sensor on one date.

    Attributes:
        sensor: ``"S1"`` (radar) or ``"S2"`` (optical).
        date: Acquisition date.
        row: Centre row on the grid.
        col: Centre column on the grid.
        area_px: Size in pixels.
        length_m: Length along the main axis.
        width_m: Width across the main axis.
        score: dB above the apron (radar) or robust z-score (optical).
        polarity: ``"bright"`` or ``"dark"`` compared with the apron.
        bbox: Pixel bounding box ``(row0, col0, row1, col1)``, end exclusive.
        lon: Longitude of the centre.
        lat: Latitude of the centre.
        confirmed: The other sensor saw an object at the same place within a few days.
        spot: Id of the parking position (0: not assigned).
    """

    sensor: Sensor
    date: date
    row: float
    col: float
    area_px: int
    length_m: float
    width_m: float
    score: float
    polarity: str
    bbox: tuple[int, int, int, int]
    lon: float | None = None
    lat: float | None = None
    confirmed: bool = False
    spot: int = 0


@dataclass
class ParkingSpot:
    """A place where objects were detected repeatedly.

    Attributes:
        id: Number of the spot.
        n_detections: Detections assigned to it.
        n_dates: Dates with a detection.
        first: First date with a detection.
        last: Last date with a detection.
        row: Mean row of the detections.
        col: Mean column of the detections.
        sensors: Sensors that saw it.
        occupancy_s1: Share of radar dates with an object here.
        occupancy_s2: Share of optical dates with an object here.
        occupancy: The larger of the two.
        kind: ``"long-term"`` or ``"intermittent"``.
        confirmed: Seen by both sensors within a few days at least once.
        length_m: Median length of the detected objects.
        lon: Longitude.
        lat: Latitude.
    """

    id: int
    n_detections: int
    n_dates: int
    first: date
    last: date
    row: float
    col: float
    sensors: list[str]
    occupancy_s1: float
    occupancy_s2: float
    occupancy: float
    kind: str
    confirmed: bool
    length_m: float
    lon: float = 0.0
    lat: float = 0.0


@dataclass
class AirfieldResult:
    """Detections of one period.

    Attributes:
        apron: ``(H, W)`` hard-surface mask.
        detections: All detections, sorted by date and sensor.
        spots: Parking positions, most occupied first.
        s1_dates: Radar dates used.
        s2_dates: Optical dates used.
        s2_skipped: Optical dates skipped as too cloudy.
        noisy_dates: Per sensor, dates with suspiciously many detections (snow, rain).
        pixel_area_ha: Area of one pixel.
    """

    apron: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    spots: list[ParkingSpot] = field(default_factory=list)
    s1_dates: list[date] = field(default_factory=list)
    s2_dates: list[date] = field(default_factory=list)
    s2_skipped: list[date] = field(default_factory=list)
    noisy_dates: dict[str, list[date]] = field(default_factory=dict)
    pixel_area_ha: float = 0.01

    @property
    def apron_area_ha(self) -> float:
        """Area of the hard surfaces."""
        return float(self.apron.sum() * self.pixel_area_ha)

    def per_date(self, sensor: Sensor) -> dict[date, int]:
        """Number of detections on each date the sensor was used."""
        dates = self.s1_dates if sensor == "S1" else self.s2_dates
        counts = dict.fromkeys(dates, 0)
        for detection in self.detections:
            if detection.sensor == sensor:
                counts[detection.date] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly summary (without the apron mask)."""
        return {
            "apron_area_ha": round(self.apron_area_ha, 1),
            "s1_dates": [str(day) for day in self.s1_dates],
            "s2_dates": [str(day) for day in self.s2_dates],
            "s2_skipped_cloudy": [str(day) for day in self.s2_skipped],
            "noisy_dates": {s: [str(d) for d in days] for s, days in self.noisy_dates.items()},
            "per_date": {
                sensor: {str(day): n for day, n in self.per_date(sensor).items()}
                for sensor in SENSORS
            },
            "spots": [asdict(spot) for spot in self.spots],
            "detections": [asdict(detection) for detection in self.detections],
        }


@dataclass(frozen=True)
class WindowActivity:
    """Objects per date in the last few months of a period."""

    label: str
    start: date
    s1_dates: int
    s1_mean: float | None
    s1_max: int | None
    s2_dates: int
    s2_mean: float | None
    s2_max: int | None
    spots_used: int


@dataclass(frozen=True)
class PeriodComparison:
    """Parking positions and object counts of a reference period against the current one.

    Each pair is ``(reference, current)``.
    """

    objects_per_date_s1: tuple[float | None, float | None]
    objects_per_date_s2: tuple[float | None, float | None]
    regular_spots: tuple[int, int]
    spots_only_before: list[ParkingSpot]
    spots_only_after: list[ParkingSpot]
    spots_in_both: int


# ---------------------------------------------------------------------- hard surfaces
def apron_mask(s2: ImageStack | None, s1: ImageStack | None, params: AirfieldParams) -> np.ndarray:
    """Hard surfaces of the main airfield: little vegetation and dark in radar."""
    if s2 is None and s1 is None:
        raise ValueError("Need Sentinel-1 or Sentinel-2 data")
    masks = []
    if s2 is not None and s2.dates:
        red, nir = s2.median("B04"), s2.median("B08")
        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = (nir - red) / (nir + red)
        masks.append(np.isfinite(ndvi) & (ndvi < params.apron_max_ndvi))
    if s1 is not None and s1.dates:
        masks.append(radar.to_db(s1.median("VV")) < params.apron_max_db)
    mask = masks[0]
    for other in masks[1:]:
        mask = mask & other
    mask = ndimage.binary_opening(mask, np.ones((2, 2)))

    labels, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())[1:]
    mask = np.isin(labels, np.flatnonzero(sizes >= params.apron_min_share * np.max(sizes)) + 1)

    holes = ndimage.binary_fill_holes(mask) & ~mask
    hole_labels, hole_count = ndimage.label(holes)
    if hole_count:
        hole_sizes = np.bincount(hole_labels.ravel())[1:]
        mask |= np.isin(hole_labels, np.flatnonzero(hole_sizes <= params.max_hole_px) + 1)
    return mask


def search_zone(apron: np.ndarray, params: AirfieldParams) -> np.ndarray:
    """The apron plus parking bays along its edges and a thin outer margin."""
    zone = ndimage.binary_closing(apron, np.ones((5, 5)))
    if params.edge_px:
        zone = ndimage.binary_dilation(zone, iterations=params.edge_px)
    # Outside the apron proper, keep only bays in wide aprons: along narrow taxiways and
    # runway edges the grass verge causes false alarms.
    apron_share = ndimage.uniform_filter(apron.astype(np.float32), size=7)
    return apron | (zone & (apron_share >= params.edge_min_share))


# ---------------------------------------------------------------------- detection
def find_blobs(
    candidates: np.ndarray,
    score: np.ndarray,
    signed: np.ndarray,
    sensor: Sensor,
    day: date,
    params: AirfieldParams,
) -> list[Detection]:
    """Object-sized connected groups of candidate pixels."""
    labels, _ = ndimage.label(candidates, structure=radar.EIGHT_NEIGHBOURS)
    detections = []
    for number, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        inside = labels[box] == number
        area = int(inside.sum())
        height, width = box[0].stop - box[0].start, box[1].stop - box[1].start
        if not params.min_px <= area <= params.max_px or max(height, width) > params.max_extent_px:
            continue
        rows, cols = np.nonzero(inside)
        rows, cols = rows + box[0].start, cols + box[1].start
        length_m, width_m = _object_size_m(rows, cols)
        detections.append(
            Detection(
                sensor=sensor,
                date=day,
                row=float(rows.mean()),
                col=float(cols.mean()),
                area_px=area,
                length_m=round(length_m, 1),
                width_m=round(width_m, 1),
                score=round(float(score[box][inside].max()), 2),
                polarity="bright" if float(np.mean(signed[box][inside])) >= 0 else "dark",
                bbox=(box[0].start, box[1].start, box[0].stop, box[1].stop),
            )
        )
    return detections


def _object_size_m(rows: np.ndarray, cols: np.ndarray) -> tuple[float, float]:
    """Length and width from the principal axes of the pixel positions."""
    if len(rows) <= 2:
        return PIXEL_SIZE_M * len(rows), PIXEL_SIZE_M
    variances = np.sort(np.linalg.eigvalsh(np.cov(np.stack([rows, cols]))))[::-1]
    # A uniform bar of length L has variance L²/12, i.e. L = sqrt(12 var) (about 4 sigma).
    length, width = 4 * np.sqrt(np.maximum(variances, 1 / 12)) * PIXEL_SIZE_M
    return float(length), float(width)


def detect_s1(
    s1: ImageStack, apron: np.ndarray, params: AirfieldParams
) -> tuple[list[Detection], list[date]]:
    """Radar detections: compact blobs far brighter than that date's apron.

    Returns the detections and the dates used (passes that cover the apron).
    """
    vv = s1.band("VV")
    zone = search_zone(apron, params)
    detections, used = [], []
    for index, day in enumerate(s1.dates):
        covered = np.isfinite(vv[index]) & (vv[index] > 0)
        if covered[apron].mean() < 0.9:  # edge of the satellite swath
            continue
        used.append(day)
        db = np.nan_to_num(radar.to_db(vv[index]), nan=-40.0)
        contrast = db - np.median(db[apron])
        candidates = zone & (contrast > params.s1_contrast_db) & (db > params.s1_min_db)
        detections += find_blobs(candidates, contrast, contrast, "S1", day, params)
    return detections, used


def detect_s2(
    s2: ImageStack, apron: np.ndarray, params: AirfieldParams
) -> tuple[list[Detection], list[date], list[date]]:
    """Optical detections: blobs unlike the apron of that date and unlike their usual look.

    Returns the detections, the dates used and the dates skipped as too cloudy.
    """
    band_indices = [s2.bands.index(band) for band in BRIGHTNESS_BANDS]
    clear = [
        index
        for index in range(len(s2.dates))
        if np.isfinite(s2.data[index][..., band_indices]).all(-1)[apron].mean()
        >= params.s2_min_clear
    ]
    if len(clear) < params.s2_min_dates:
        return [], [], list(s2.dates)

    brightness_over_time = s2.data[clear][..., band_indices].mean(axis=-1)
    usual = nanmedian(brightness_over_time)
    usual_spread = MAD_TO_SIGMA * nanmedian(np.abs(brightness_over_time - usual)) + 30.0
    zone = search_zone(apron, params)

    detections, used, skipped = [], [], []
    for index, day in enumerate(s2.dates):
        if index not in clear:
            skipped.append(day)
            continue
        used.append(day)
        bands = s2.data[index][..., band_indices]
        valid = np.isfinite(bands).all(axis=-1)
        brightness = np.where(valid, bands.mean(axis=-1), np.nan)
        apron_values = brightness[apron & valid]
        level = np.median(apron_values)
        spread = MAD_TO_SIGMA * np.median(np.abs(apron_values - level)) + 30.0
        deviation = brightness - level
        z_score = np.abs(deviation) / spread
        near_gap = ndimage.binary_dilation(~valid, iterations=3)  # cloud and shadow edges
        unusual = np.abs(brightness - usual)
        # Must stand out from the apron today AND from the pixel's usual look (not paint).
        candidates = (
            zone
            & valid
            & ~near_gap
            & (z_score > params.s2_k)
            & (np.abs(deviation) > params.s2_abs_dn)
            & (unusual > params.s2_abs_dn / 2)
            & (unusual / usual_spread > params.s2_time_z)
        )
        z_values = np.nan_to_num(z_score)
        detections += find_blobs(candidates, z_values, deviation, "S2", day, params)
    return detections, used, skipped


# ---------------------------------------------------------------------- grouping
def confirm_across_sensors(detections: list[Detection], params: AirfieldParams) -> None:
    """Mark radar and optical detections close in time and space as confirmed."""
    radar_detections = [d for d in detections if d.sensor == "S1"]
    for optical in (d for d in detections if d.sensor == "S2"):
        for other in radar_detections:
            close_in_time = abs((optical.date - other.date).days) <= params.match_days
            distance = np.hypot(optical.row - other.row, optical.col - other.col)
            if close_in_time and distance <= params.match_px:
                optical.confirmed = other.confirmed = True


def group_into_spots(
    detections: list[Detection],
    shape: tuple[int, int],
    dates_per_sensor: dict[Sensor, int],
    params: AirfieldParams,
) -> list[ParkingSpot]:
    """Parking positions: peaks of the detection density map.

    Each detection is assigned to the nearest peak, which keeps adjacent parking stands
    (about 3 px apart) separate. Detections far from every peak keep spot 0.
    """
    if not detections:
        return []
    density = np.zeros(shape, np.float32)
    for detection in detections:
        density[round(detection.row), round(detection.col)] += 1
    density = ndimage.gaussian_filter(density, sigma=0.8)
    size = 2 * params.spot_radius_px + 1
    peaks = (density == ndimage.maximum_filter(density, size=size)) & (density > 0.05)
    peak_rows, peak_cols = np.nonzero(peaks)
    if len(peak_rows) == 0:
        return []

    members: dict[int, list[Detection]] = {}
    for detection in detections:
        distances = np.hypot(peak_rows - detection.row, peak_cols - detection.col)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= params.spot_radius_px + 1.5:
            members.setdefault(nearest, []).append(detection)

    spots = [
        _make_spot(spot_id, members[peak], dates_per_sensor, params)
        for spot_id, peak in enumerate(sorted(members), start=1)
    ]
    spots.sort(key=lambda spot: (-spot.occupancy, -spot.n_detections))
    return spots


def _make_spot(
    spot_id: int,
    members: list[Detection],
    dates_per_sensor: dict[Sensor, int],
    params: AirfieldParams,
) -> ParkingSpot:
    for detection in members:
        detection.spot = spot_id
    occupancy = {
        sensor: len({d.date for d in members if d.sensor == sensor})
        / max(dates_per_sensor[sensor], 1)
        for sensor in SENSORS
    }
    best = max(occupancy.values())
    dates = sorted({d.date for d in members})
    return ParkingSpot(
        id=spot_id,
        n_detections=len(members),
        n_dates=len(dates),
        first=dates[0],
        last=dates[-1],
        row=float(np.mean([d.row for d in members])),
        col=float(np.mean([d.col for d in members])),
        sensors=sorted({d.sensor for d in members}),
        occupancy_s1=round(occupancy["S1"], 2),
        occupancy_s2=round(occupancy["S2"], 2),
        occupancy=round(best, 2),
        kind="long-term" if best >= params.long_term_occupancy else "intermittent",
        confirmed=any(d.confirmed for d in members),
        length_m=float(np.median([d.length_m for d in members])),
    )


def noisy_dates(detections: list[Detection], sensor: Sensor, factor: float) -> list[date]:
    """Dates with far more detections than usual: snow, rain or wind, not objects."""
    counts: dict[date, int] = {}
    for detection in detections:
        if detection.sensor == sensor:
            counts[detection.date] = counts.get(detection.date, 0) + 1
    if len(counts) < 5:
        return []
    typical = max(float(np.median(list(counts.values()))), 2.0)
    return sorted(day for day, count in counts.items() if count > factor * typical)


def detect_objects(
    s2: ImageStack | None,
    s1: ImageStack | None,
    params: AirfieldParams | None = None,
    apron: np.ndarray | None = None,
) -> AirfieldResult:
    """Find objects on the airfield in every usable acquisition of one period.

    Args:
        s2: Sentinel-2 scenes (or None).
        s1: Sentinel-1 passes (or None), aligned to the Sentinel-2 grid if both are given.
        params: Thresholds; defaults to :class:`AirfieldParams`.
        apron: A fixed hard-surface mask, e.g. to compare two periods on the same mask.
    """
    params = params or AirfieldParams()
    if s1 is not None and s2 is not None:
        s1 = s1.align_to(s2)
    grid = s2 if s2 is not None else s1
    if grid is None:
        raise ValueError("Need Sentinel-1 or Sentinel-2 data")
    if apron is None:
        apron = apron_mask(s2, s1, params)
    result = AirfieldResult(apron, pixel_area_ha=grid.pixel_area_ha)
    if not apron.any():
        log.warning("No airfield hard surfaces found in the area: nothing to monitor")
        return result

    detections: list[Detection] = []
    if s2 is not None and s2.dates:
        optical, result.s2_dates, result.s2_skipped = detect_s2(s2, apron, params)
        detections += optical
    if s1 is not None and s1.dates:
        radar_detections, result.s1_dates = detect_s1(s1, apron, params)
        detections += radar_detections

    for sensor in SENSORS:
        noisy = noisy_dates(detections, sensor, params.noisy_factor)
        if noisy:
            result.noisy_dates[sensor] = noisy
    confirm_across_sensors(detections, params)
    dates_per_sensor: dict[Sensor, int] = {"S1": len(result.s1_dates), "S2": len(result.s2_dates)}
    result.spots = group_into_spots(detections, apron.shape, dates_per_sensor, params)

    result.detections = sorted(detections, key=lambda d: (d.date, d.sensor))
    _add_coordinates(result, grid)
    return result


def _add_coordinates(result: AirfieldResult, grid: ImageStack) -> None:
    """Fill in longitude and latitude of every detection and spot."""
    for detection in result.detections:
        lon, lat = grid.pixel_to_lonlat(detection.row, detection.col)
        detection.lon, detection.lat = round(lon, 6), round(lat, 6)
    for spot in result.spots:
        lon, lat = grid.pixel_to_lonlat(spot.row, spot.col)
        spot.lon, spot.lat = round(lon, 6), round(lat, 6)


# ---------------------------------------------------------------------- summaries
def activity_by_window(
    result: AirfieldResult, end: date, months: list[int]
) -> list[WindowActivity]:
    """Objects per date over the last 1, 2, 3 ... months of the period."""
    activity = []
    for count in months:
        start = end - relativedelta(months=count)
        s1 = [n for day, n in result.per_date("S1").items() if day >= start]
        s2 = [n for day, n in result.per_date("S2").items() if day >= start]
        activity.append(
            WindowActivity(
                label=f"last {count} month{'s' if count > 1 else ''}",
                start=start,
                s1_dates=len(s1),
                s1_mean=round(float(np.mean(s1)), 1) if s1 else None,
                s1_max=max(s1, default=None),
                s2_dates=len(s2),
                s2_mean=round(float(np.mean(s2)), 1) if s2 else None,
                s2_max=max(s2, default=None),
                spots_used=len({d.spot for d in result.detections if d.date >= start}),
            )
        )
    return activity


def compare_periods(
    before: AirfieldResult, after: AirfieldResult, match_px: float = 3.0
) -> PeriodComparison:
    """Parking positions used regularly (>= 20% of dates) in two periods on one grid."""

    def mean_count(result: AirfieldResult, sensor: Sensor) -> float | None:
        counts = list(result.per_date(sensor).values())
        return round(float(np.mean(counts)), 1) if counts else None

    def is_near(spot: ParkingSpot, others: list[ParkingSpot]) -> bool:
        return any(np.hypot(spot.row - o.row, spot.col - o.col) <= match_px for o in others)

    regular_before = [spot for spot in before.spots if spot.occupancy >= 0.2]
    regular_after = [spot for spot in after.spots if spot.occupancy >= 0.2]
    return PeriodComparison(
        objects_per_date_s1=(mean_count(before, "S1"), mean_count(after, "S1")),
        objects_per_date_s2=(mean_count(before, "S2"), mean_count(after, "S2")),
        regular_spots=(len(regular_before), len(regular_after)),
        spots_only_before=[s for s in regular_before if not is_near(s, regular_after)],
        spots_only_after=[s for s in regular_after if not is_near(s, regular_before)],
        spots_in_both=sum(1 for s in regular_after if is_near(s, regular_before)),
    )


def summary_text(
    result: AirfieldResult,
    period: TimeWindow,
    activity: list[WindowActivity],
    comparison: PeriodComparison | None = None,
    reference: TimeWindow | None = None,
) -> str:
    """Plain-text summary of the detections of one period."""
    long_term = sum(1 for spot in result.spots if spot.kind == "long-term")
    confirmed = sum(1 for spot in result.spots if spot.confirmed)
    lines = [
        f"Objects on airfield hard surfaces, {period.start}..{period.end}",
        f"Apron/taxiway/runway area monitored: {result.apron_area_ha:.0f} ha.",
        f"Radar (S1) dates: {len(result.s1_dates)}; clear optical (S2) dates: "
        f"{len(result.s2_dates)} ({len(result.s2_skipped)} too cloudy).",
        f"Parking positions with objects: {len(result.spots)} ({long_term} occupied on most "
        f"dates, {len(result.spots) - long_term} intermittent); {confirmed} confirmed by both "
        "radar and optical.",
    ]
    if activity:
        lines.append("\nActivity (objects per date, radar | optical):")
        for window in activity:
            s1 = _mean_and_max(window.s1_mean, window.s1_max)
            s2 = _mean_and_max(window.s2_mean, window.s2_max)
            lines.append(
                f"  {window.label:<15} S1 {s1:<18} | S2 {s2}  ({window.spots_used} positions used)"
            )
    lines += _trend_lines(result.per_date("S1"))
    if result.noisy_dates.get("S1"):
        noisy = ", ".join(str(day) for day in result.noisy_dates["S1"])
        lines.append(f"Noisy radar dates (snow/rain?): {noisy}")
    if comparison and reference:
        lines += [
            f"\nCompared with {reference.start}..{reference.end}:",
            "  objects per radar date: {} -> {}".format(*comparison.objects_per_date_s1),
            "  objects per optical date: {} -> {}".format(*comparison.objects_per_date_s2),
            "  regularly used positions: {} -> {} ".format(*comparison.regular_spots)
            + f"({comparison.spots_in_both} in both, {len(comparison.spots_only_after)} new, "
            f"{len(comparison.spots_only_before)} no longer used)",
        ]
    return "\n".join(lines)


def _mean_and_max(mean: float | None, maximum: int | None) -> str:
    return f"{mean} avg / {maximum} max" if mean is not None else "n/a"


def _trend_lines(per_date: dict[date, int]) -> list[str]:
    if len(per_date) < 4:
        return []
    counts = [per_date[day] for day in sorted(per_date)]
    half = len(counts) // 2
    first, second = float(np.mean(counts[:half])), float(np.mean(counts[half:]))
    if second > first * 1.2:
        trend = "more"
    elif second < first / 1.2:
        trend = "fewer"
    else:
        trend = "about the same number of"
    return [
        f"Trend: {trend} objects in the second half of the period "
        f"({first:.1f} -> {second:.1f} per radar date)."
    ]
