"""Per-date detection of large objects (e.g. parked aircraft) on airfield hard surfaces.

1. Apron mask: hard surfaces of the airfield (runways, taxiways, aprons), i.e.
   low vegetation in Sentinel-2 AND dark in Sentinel-1 (smooth concrete reflects radar away
   from the sensor). Only the main airfield complex is kept; plane-sized holes are filled
   (an aircraft parked in the same spot all the time is "not concrete" in the median).
2. Per date, objects = compact blobs on the apron that stand out from that date's apron
   surface:
     * Sentinel-1: VV backscatter far above the apron level. Metal airframes are strong
       corner reflectors (typically -5..+10 dB vs. ~-20 dB for concrete). Works through clouds.
     * Sentinel-2: much brighter or darker than the apron (white/grey airframes, shadows).
3. Blobs from all dates are grouped into "spots" (parking positions). A spot's
   occupancy (share of dates with an object) separates long-term parked objects from
   arrivals/departures. Spots seen by both sensors within a few days are "confirmed".

At 10 m/px a narrow-body airliner or a large military aircraft is ~3-7 px: enough to say
"something big and metallic is parked here", not to identify it. Thresholds are in
`DetectorParams`; a trained model can replace `detect_s1` / `detect_s2` later.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from datetime import date

import numpy as np
from scipy import ndimage

from pixel_patrol.data.stack import ImageStack


@dataclass
class DetectorParams:
    # apron mask
    apron_max_ndvi: float = 0.3
    apron_max_db: float = -13.0     # median S1 VV of concrete is ~-20 dB
    apron_min_frac: float = 0.05    # keep components >= 5% of the largest (main airfield)
    max_hole_px: int = 150          # fill holes up to 1.5 ha (parked aircraft in the median)
    edge_px: int = 2                # also search this far outside the apron (edge-parked aircraft)
    edge_min_share: float = 0.5     # ...but only where >= 50% of the 70x70 m surroundings is apron
    noisy_factor: float = 2.5       # date with > 2.5x median detections = noisy (snow, rain, wind)
    # objects
    min_px: int = 2                 # 200 m²
    max_px: int = 100               # 1 ha
    max_extent_px: int = 12         # 120 m bounding box side
    s1_contrast_db: float = 10.0    # above the apron level of that date
    s1_min_db: float = -8.0
    s2_k: float = 6.0               # robust z vs. apron brightness of that date
    s2_abs_dn: float = 600.0
    s2_min_clear: float = 0.8       # min clear share of the apron for a date to be used
    s2_min_dates: int = 5           # min clear dates (temporal reference against static paint)
    s2_time_z: float = 3.0          # robust z vs. the pixel's own temporal median
    # grouping
    spot_radius_px: int = 1
    long_term_occupancy: float = 0.5
    match_days: int = 3
    match_px: float = 3.0


@dataclass
class Detection:
    sensor: str                     # "S2" | "S1"
    date: date
    row: float
    col: float
    area_px: int
    length_m: float
    width_m: float
    score: float                    # dB above apron (S1) or robust z (S2)
    polarity: str                   # "bright" | "dark"
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    lon: float | None = None
    lat: float | None = None
    confirmed: bool = False
    spot: int | None = None


@dataclass
class DetectionResult:
    detections: list[Detection]
    apron: np.ndarray                               # (H, W) bool
    s2_dates: list[date] = field(default_factory=list)
    s1_dates: list[date] = field(default_factory=list)
    s2_skipped: list[date] = field(default_factory=list)   # too cloudy
    spots: list[dict] = field(default_factory=list)
    noisy_dates: dict[str, list[str]] = field(default_factory=dict)

    def per_date(self) -> dict[str, dict[str, int]]:
        out = {s: {str(d): 0 for d in ds} for s, ds in (("S2", self.s2_dates), ("S1", self.s1_dates))}
        for d in self.detections:
            out[d.sensor][str(d.date)] += 1
        return out

    def to_dict(self) -> dict:
        return {"detections": [asdict(d) for d in self.detections], "spots": self.spots,
                "s2_dates": [str(d) for d in self.s2_dates],
                "s1_dates": [str(d) for d in self.s1_dates],
                "s2_skipped_cloudy": [str(d) for d in self.s2_skipped],
                "per_date": self.per_date(),
                "noisy_dates": self.noisy_dates,
                "apron_area_ha": float(self.apron.sum() * 0.01)}


def _nanmedian(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(x)


# ---------------------------------------------------------------- apron mask
def apron_mask(s2: ImageStack | None, s1: ImageStack | None, p: DetectorParams) -> np.ndarray:
    m = None
    if s2 is not None and len(s2.dates):
        c = s2.composite()
        r, nir = c[s2.bands.index("B04")], c[s2.bands.index("B08")]
        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = (nir - r) / (nir + r)
        m = np.isfinite(ndvi) & (ndvi < p.apron_max_ndvi)
    if s1 is not None and len(s1.dates):
        dark = _db(_nanmedian(s1.data[..., s1.bands.index("VV")])) < p.apron_max_db
        m = dark if m is None else (m & dark)
    m = ndimage.binary_opening(m, np.ones((2, 2)))
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = np.isin(lab, np.nonzero(sizes >= p.apron_min_frac * sizes.max())[0] + 1)
    holes = ndimage.binary_fill_holes(m) & ~m
    hl, hn = ndimage.label(holes)
    if hn:
        hs = ndimage.sum(holes, hl, range(1, hn + 1))
        m |= np.isin(hl, np.nonzero(hs <= p.max_hole_px)[0] + 1)
    return m


def search_zone(apron: np.ndarray, p: DetectorParams) -> np.ndarray:
    """Apron + bays along its edge where aircraft park (closing) + a thin outer margin."""
    z = ndimage.binary_closing(apron, np.ones((5, 5)), iterations=1)
    if p.edge_px:
        z = ndimage.binary_dilation(z, iterations=p.edge_px)
    # Outside the apron proper, only keep wide-apron bays: on narrow taxiways/runway edges
    # the grass verge produces false alarms.
    share = ndimage.uniform_filter(apron.astype(np.float32), size=7)
    return apron | (z & (share >= p.edge_min_share))


# ---------------------------------------------------------------- blobs
def _blobs(cand: np.ndarray, score: np.ndarray, sign: np.ndarray, p: DetectorParams):
    lab, _ = ndimage.label(cand, structure=np.ones((3, 3)))
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        sel = lab[sl] == i
        area = int(sel.sum())
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (p.min_px <= area <= p.max_px) or max(h, w) > p.max_extent_px:
            continue
        rows, cols = np.nonzero(sel)
        rr, cc = rows + sl[0].start, cols + sl[1].start
        if area > 2:  # principal axes -> orientation-free length / width
            ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([rr, cc]))))[::-1]
            length, width = (4 * np.sqrt(np.maximum(ev, 1 / 12)) * 10).tolist()
        else:
            length, width = 10.0 * area, 10.0
        yield {"row": float(rr.mean()), "col": float(cc.mean()), "area_px": area,
                   "length_m": round(length, 1), "width_m": round(width, 1),
                   "score": round(float(score[sl][sel].max()), 2),
                   "polarity": "bright" if float(np.mean(sign[sl][sel])) >= 0 else "dark",
                   "bbox": (int(sl[0].start), int(sl[1].start), int(sl[0].stop), int(sl[1].stop))}


# ---------------------------------------------------------------- detectors
def detect_s1(s1: ImageStack, apron: np.ndarray, p: DetectorParams):
    vv = s1.data[..., s1.bands.index("VV")]
    zone = search_zone(apron, p)
    used, dets = [], []
    for t, d in enumerate(s1.dates):
        cov = np.isfinite(vv[t]) & (vv[t] > 0)
        if cov[apron].mean() < 0.9:   # edge of swath
            continue
        used.append(d)
        db = np.nan_to_num(_db(vv[t]), nan=-40)
        level = np.median(db[apron])
        contrast = db - level
        cand = zone & (contrast > p.s1_contrast_db) & (db > p.s1_min_db)
        dets += [Detection("S1", d, **b) for b in _blobs(cand, contrast, contrast, p)]
    return dets, used


def detect_s2(s2: ImageStack, apron: np.ndarray, p: DetectorParams):
    idx = [s2.bands.index(b) for b in ("B02", "B03", "B04", "B08")]
    zone = search_zone(apron, p)
    used, skipped, dets = [], [], []
    clear = [t for t in range(len(s2.dates))
             if np.isfinite(s2.data[t][..., idx]).all(-1)[apron].mean() >= p.s2_min_clear]
    if len(clear) < p.s2_min_dates:
        # Without a temporal reference, static paint (runway markings) looks like objects.
        return [], [], list(s2.dates)
    stack = s2.data[clear][..., idx].mean(-1)                         # (T', H, W) brightness
    tmed = _nanmedian(stack)
    tmad = 1.4826 * _nanmedian(np.abs(stack - tmed)) + 30.0
    for t, d in enumerate(s2.dates):
        x = s2.data[t][..., idx]
        valid = np.isfinite(x).all(-1)
        if t not in clear:
            skipped.append(d)
            continue
        used.append(d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b = np.nanmean(x, -1)
        ref = b[apron & valid]
        level = np.median(ref)
        spread = 1.4826 * np.median(np.abs(ref - level)) + 30.0
        dev = b - level
        z = np.abs(dev) / spread
        near_gap = ndimage.binary_dilation(~valid, iterations=3)  # cloud/shadow edges
        # Must stand out from the apron today AND from this pixel's usual look (not paint).
        tdev = np.abs(b - tmed)
        cand = zone & valid & ~near_gap & (z > p.s2_k) & (np.abs(dev) > p.s2_abs_dn) & \
            (tdev > p.s2_abs_dn / 2) & (tdev / tmad > p.s2_time_z)
        dets += [Detection("S2", d, **bb) for bb in _blobs(cand, np.nan_to_num(z), dev, p)]
    return dets, used, skipped


# ---------------------------------------------------------------- grouping
def _confirm(dets: list[Detection], p: DetectorParams) -> None:
    s1 = [d for d in dets if d.sensor == "S1"]
    for a in (d for d in dets if d.sensor == "S2"):
        for b in s1:
            if abs((a.date - b.date).days) <= p.match_days and \
                    np.hypot(a.row - b.row, a.col - b.col) <= p.match_px:
                a.confirmed = b.confirmed = True


def _spots(dets: list[Detection], shape, n_dates: dict[str, int], p: DetectorParams) -> list[dict]:
    """Parking positions = local maxima of the detection-density map; each detection is
    assigned to the nearest peak. Keeps adjacent stands (~3 px apart) separate."""
    if not dets:
        return []
    heat = np.zeros(shape, np.float32)
    for d in dets:
        heat[round(d.row), round(d.col)] += 1
    heat = ndimage.gaussian_filter(heat, sigma=0.8)
    peaks = (heat == ndimage.maximum_filter(heat, size=2 * p.spot_radius_px + 1)) & (heat > 0.05)
    pr, pc = np.nonzero(peaks)
    if len(pr) == 0:
        return []
    groups: dict[int, list[Detection]] = {}
    for d in dets:
        dist = np.hypot(pr - d.row, pc - d.col)
        k = int(dist.argmin())
        if dist[k] <= p.spot_radius_px + 1.5:
            groups.setdefault(k, []).append(d)
    spots = []
    for i, (k, members) in enumerate(sorted(groups.items()), 1):
        for d in members:
            d.spot = i
        occ = {s: len({d.date for d in members if d.sensor == s}) / max(n_dates[s], 1)
               for s in ("S1", "S2")}
        occupancy = max(occ.values())
        dates = sorted({d.date for d in members})
        spots.append({
            "id": i, "n_detections": len(members), "n_dates": len(dates),
            "first": str(dates[0]), "last": str(dates[-1]),
            "row": float(np.mean([d.row for d in members])),
            "col": float(np.mean([d.col for d in members])),
            "sensors": sorted({d.sensor for d in members}),
            "occupancy_s1": round(occ["S1"], 2), "occupancy_s2": round(occ["S2"], 2),
            "occupancy": round(occupancy, 2),
            "kind": "long-term" if occupancy >= p.long_term_occupancy else "intermittent",
            "confirmed": any(d.confirmed for d in members),
            "length_m": float(np.median([d.length_m for d in members])),
        })
    for d in dets:   # unassigned stragglers
        if d.spot is None:
            d.spot = 0
    spots.sort(key=lambda s: (-s["occupancy"], -s["n_detections"]))
    return spots


def detect_objects(s2: ImageStack | None, s1: ImageStack | None,
                   params: DetectorParams | None = None,
                   apron: np.ndarray | None = None) -> DetectionResult:
    """`apron`: optionally pass a fixed mask (e.g. to compare two periods on the same mask)."""
    p = params or DetectorParams()
    if s2 is None and s1 is None:
        raise ValueError("Need at least one of S2 / S1")
    if s1 is not None and s2 is not None:
        s1 = s1.align_to(s2)
    ref = s2 if s2 is not None else s1
    if apron is None:
        apron = apron_mask(s2, s1, p)
    res = DetectionResult([], apron)
    dets: list[Detection] = []
    if s2 is not None and len(s2.dates):
        d2, res.s2_dates, res.s2_skipped = detect_s2(s2, apron, p)
        dets += d2
    if s1 is not None and len(s1.dates):
        d1, res.s1_dates = detect_s1(s1, apron, p)
        dets += d1
    for sensor in ("S1", "S2"):
        counts = {}
        for d in dets:
            if d.sensor == sensor:
                counts[d.date] = counts.get(d.date, 0) + 1
        if len(counts) >= 5:
            med = float(np.median(list(counts.values())))
            noisy = {d for d, n in counts.items() if n > p.noisy_factor * max(med, 2)}
            res.noisy_dates[sensor] = sorted(str(d) for d in noisy)
    _confirm(dets, p)
    for d in dets:
        d.lon, d.lat = (round(v, 6) for v in ref.pixel_to_lonlat(d.row, d.col))
    res.spots = _spots(dets, apron.shape, {"S1": len(res.s1_dates), "S2": len(res.s2_dates)}, p)
    for s in res.spots:
        s["lon"], s["lat"] = (round(v, 6) for v in ref.pixel_to_lonlat(s["row"], s["col"]))
    res.detections = sorted(dets, key=lambda d: (d.date, d.sensor))
    return res


# ---------------------------------------------------------------- summaries
def window_stats(res: DetectionResult, end: date, months: list[int]) -> list[dict]:
    """Activity for nested windows (last 1, 2, 3 months ...) computed from one download."""
    from dateutil.relativedelta import relativedelta

    per = res.per_date()
    rows = []
    for m in months:
        start = end - relativedelta(months=m)
        row = {"window": f"last {m} month{'s' if m > 1 else ''}", "start": str(start)}
        for sensor in ("S1", "S2"):
            counts = [n for d, n in per[sensor].items() if date.fromisoformat(d) >= start]
            row[f"{sensor}_dates"] = len(counts)
            row[f"{sensor}_mean"] = round(float(np.mean(counts)), 1) if counts else None
            row[f"{sensor}_max"] = max(counts) if counts else None
        row["spots_used"] = len({d.spot for d in res.detections if d.date >= start})
        rows.append(row)
    return rows


def compare_periods(a: DetectionResult, b: DetectionResult, match_px: float = 3.0) -> dict:
    """Parking positions used in period A vs. B (same grid)."""
    def mean_count(r, sensor):
        v = list(r.per_date()[sensor].values())
        return round(float(np.mean(v)), 1) if v else None

    sa = [s for s in a.spots if s["occupancy"] >= 0.2]
    sb = [s for s in b.spots if s["occupancy"] >= 0.2]

    def near(s, pool):
        return any(np.hypot(s["row"] - t["row"], s["col"] - t["col"]) <= match_px for t in pool)

    return {
        "objects_per_date_S1": [mean_count(a, "S1"), mean_count(b, "S1")],
        "objects_per_date_S2": [mean_count(a, "S2"), mean_count(b, "S2")],
        "regular_spots": [len(sa), len(sb)],
        "spots_only_before": [s for s in sa if not near(s, sb)],
        "spots_only_after": [s for s in sb if not near(s, sa)],
        "spots_both": sum(1 for s in sb if near(s, sa)),
    }
