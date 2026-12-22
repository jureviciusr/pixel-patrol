"""Generic site comparison over several periods (non-airfield: garrisons, depots, fields).

For sites without a clean concrete backdrop, two radar (S1) signals are used:

1. Persistent metal: compact spots much brighter than their surroundings (+8 dB vs. a
   150 m local median) on >= 40% of the passes in a period, i.e. parked most of the period.
   Fixed structures (bright in the median of ALL periods) are excluded.
2. Backscatter change between periods: per-pixel median VV / VH difference (dB) with the
   global shift (snow, soil moisture) and field-scale patterns (~300 m high-pass) removed.
   Compact strong increases = new objects/material/structures; decreases = removed.
   VH (cross-pol) is especially sensitive to complex objects like vehicles, tents, stacks.

Optical (S2) is used for the visual record: the clearest scene per period (snow kept;
dark vehicles and tracks stand out on snow).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from pixel_patrol.data.stack import ImageStack


@dataclass
class SiteParams:
    static_db: float = -6.0          # median VV over all periods above this = fixed structure
    contrast_db: float = 8.0         # metal spot: this much above 150 m local median
    min_db: float = -6.0
    persist: float = 0.4             # share of passes for "parked most of the period"
    local_px: int = 15
    change_db: float = 4.0           # compact backscatter change threshold
    highpass_px: int = 31            # remove patterns larger than ~300 m (fields, moisture)
    smooth_px: int = 3               # 30 m averaging against speckle
    min_cluster_px: int = 3
    min_significant_ha: float = 0.3  # never call smaller clusters significant


def _db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(x)


def _nanmedian(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def static_mask(stacks: list[ImageStack], p: SiteParams) -> np.ndarray:
    vv = np.concatenate([_db(s.data[..., s.bands.index("VV")]) for s in stacks])
    return ndimage.binary_dilation(_nanmedian(vv) > p.static_db, iterations=1)


def metal_frequency(s1: ImageStack, static: np.ndarray, p: SiteParams):
    """-> (frequency map (H,W), spots per pass list)."""
    d = np.nan_to_num(_db(s1.data[..., s1.bands.index("VV")]), nan=-30)
    hits, per_pass = [], []
    for t in range(len(s1.dates)):
        bg = ndimage.median_filter(d[t], size=p.local_px)
        c = (d[t] > np.maximum(p.min_db, bg + p.contrast_db)) & ~static
        c = ndimage.binary_opening(c, np.ones((1, 2))) | ndimage.binary_opening(c, np.ones((2, 1)))
        hits.append(c)
        per_pass.append(int(ndimage.label(c, np.ones((3, 3)))[1]))
    return (np.mean(hits, 0) if hits else np.zeros(d.shape[1:])), per_pass


def median_db(s1: ImageStack, band: str, smooth_px: int) -> np.ndarray:
    lin = np.nan_to_num(_nanmedian(s1.data[..., s1.bands.index(band)]))
    return _db(np.maximum(ndimage.uniform_filter(lin, smooth_px), 1e-6))


def footprint(stacks: list[ImageStack], p: SiteParams) -> np.ndarray:
    """Pixels covered in every period, minus a border of highpass/2 (filters are unreliable
    near the AOI edge; otherwise edge artifacts look like change)."""
    ok = np.ones(stacks[0].data.shape[1:3], bool)
    for s in stacks:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ok &= np.isfinite(np.nanmax(s.data[..., 0], 0)) & (np.nanmax(s.data[..., 0], 0) > 0)
    ok = ndimage.binary_erosion(ok, iterations=p.highpass_px // 2, border_value=0)
    return ok


def track_of(d) -> int:
    """Sentinel-1 repeats each track every 6 days (12-day cycle x 2 satellites)."""
    return d.toordinal() % 6


def _by_track(s1: ImageStack) -> dict[int, ImageStack]:
    out: dict[int, list[int]] = {}
    for i, d in enumerate(s1.dates):
        out.setdefault(track_of(d), []).append(i)
    return {k: ImageStack(s1.data[v], [s1.dates[i] for i in v], s1.bands, s1.x, s1.y, s1.crs)
            for k, v in out.items()}


def _track_matched_diff(a: ImageStack, b: ImageStack, band: str, p: SiteParams) -> np.ndarray:
    """Mean over tracks present in both periods of (median_b - median_a) in dB. Viewing geometry
    then matches exactly; metal structures look very different from different tracks."""
    ta, tb = _by_track(a), _by_track(b)
    common = sorted(set(ta) & set(tb))
    if not common:
        return median_db(b, band, p.smooth_px) - median_db(a, band, p.smooth_px)
    diffs = [median_db(tb[k], band, p.smooth_px) - median_db(ta[k], band, p.smooth_px) for k in common]
    return np.mean(diffs, 0)


def backscatter_change(a: ImageStack, b: ImageStack, p: SiteParams,
                       valid: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """b minus a, per band, track-matched, global shift + field-scale pattern removed."""
    if valid is None:
        valid = footprint([a, b], p)
    out = {}
    for band in ("VV", "VH"):
        d = _track_matched_diff(a, b, band, p)
        d = np.nan_to_num(d - np.nanmedian(d[valid]))
        d = d - ndimage.median_filter(d, size=p.highpass_px)
        d[~valid] = 0.0
        out[band] = d
    return out


def change_clusters(change: dict[str, np.ndarray], to_lonlat, p: SiteParams,
                    pixel_area_ha: float = 0.01, top: int = 25) -> list[dict]:
    """Compact areas where VV or VH changed by more than change_db."""
    vv, vh = change["VV"], change["VH"]
    out = []
    for sign, name in ((1, "brighter"), (-1, "darker")):
        m = (sign * vv > p.change_db) | (sign * vh > p.change_db)
        lab, _n = ndimage.label(m, np.ones((3, 3)))
        for i, sl in enumerate(ndimage.find_objects(lab), 1):
            sel = lab[sl] == i
            area = int(sel.sum())
            if area < p.min_cluster_px:
                continue
            rr, cc = np.nonzero(sel)
            r, c = rr.mean() + sl[0].start, cc.mean() + sl[1].start
            lon, lat = to_lonlat(r, c)
            out.append({"change": name, "area_ha": round(area * pixel_area_ha, 2),
                        "dVV_db": round(float(vv[sl][sel].mean()), 1),
                        "dVH_db": round(float(vh[sl][sel].mean()), 1),
                        "row": round(float(r), 1), "col": round(float(c), 1),
                        "lat": round(lat, 5), "lon": round(lon, 5),
                        "bbox": [int(sl[0].start), int(sl[1].start), int(sl[0].stop), int(sl[1].stop)]})
    out.sort(key=lambda x: -x["area_ha"] * max(abs(x["dVV_db"]), abs(x["dVH_db"])))
    return out[:top]


def best_optical(s2: ImageStack | None, min_clear: float = 0.5) -> int | None:
    if s2 is None or not len(s2.dates):
        return None
    v = s2.valid.reshape(len(s2.dates), -1).mean(1)
    t = int(v.argmax())
    return t if v[t] >= min_clear else None


def noise_change(s1: ImageStack, p: SiteParams) -> dict[str, np.ndarray] | None:
    """Change map between alternating passes (per track) of one period; None if too few passes."""
    n = len(s1.dates)
    if n < 4:
        return None
    def sub(idx):
        return ImageStack(s1.data[idx], [s1.dates[i] for i in idx], s1.bands, s1.x, s1.y, s1.crs)
    # Alternate passes WITHIN each track, so both halves have the same viewing geometries.
    half_a, half_b, seen = [], [], {}
    for i, d in enumerate(s1.dates):
        k = track_of(d)
        (half_a if seen.get(k, 0) % 2 == 0 else half_b).append(i)
        seen[k] = seen.get(k, 0) + 1
    if len(half_a) < 2 or len(half_b) < 2:
        return None
    return backscatter_change(sub(half_a), sub(half_b), p)


def noise_floor_ha(s1: ImageStack, p: SiteParams, pixel_area_ha: float = 0.01,
                   region: np.ndarray | None = None,
                   change: dict[str, np.ndarray] | None = None) -> float | None:
    """Largest 'change' cluster between two halves of ONE period (odd vs even passes).

    Nothing real changes between interleaved passes of the same month, so this is what
    speckle + weather alone produce with this many passes. Real changes must be larger.
    `region`: only count chance clusters there (the largest chance cluster grows with the area
    searched, so a small AOI should be judged against noise in an area of its own size).
    `change`: precomputed noise_change(s1, p) (it is the expensive part).
    """
    ch = change if change is not None else noise_change(s1, p)
    if ch is None:
        return None
    if region is not None:
        ch = {k: np.where(region, v, 0.0) for k, v in ch.items()}
    cl = change_clusters(ch, lambda r, c: (0.0, 0.0), p, pixel_area_ha, top=10**6)
    return max((c["area_ha"] for c in cl), default=0.0)
