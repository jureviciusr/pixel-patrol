"""Compare before/after segmentation results and quantify change."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from pixel_patrol.models.base import ChangeModel, SegmentationResult

DEFAULT_PIXEL_AREA_HA = 0.01  # 10 m x 10 m


@dataclass
class ChangeReport:
    class_area_before_ha: dict[str, float]
    class_area_after_ha: dict[str, float]
    transitions_ha: dict[str, float]          # "vegetation->built_up": 1.2
    changed_fraction: float
    valid_fraction: float
    changed_area_ha: float = 0.0
    change_score_mean: float | None = None
    change_regions: list[dict] = field(default_factory=list)
    new_objects: list[dict] = field(default_factory=list)


def compare(model: ChangeModel, before: SegmentationResult, after: SegmentationResult,
            score_threshold: float | None = None, pixel_area_ha: float = DEFAULT_PIXEL_AREA_HA,
            to_lonlat: Callable[[float, float], tuple[float, float]] | None = None,
            min_region_px: int = 10, max_regions: int = 20) -> tuple[ChangeReport, np.ndarray]:
    thr = model.change_threshold if score_threshold is None else score_threshold
    classes = before.classes
    unknown = classes.index("unknown") if "unknown" in classes else -1
    valid = (before.mask != unknown) & (after.mask != unknown)
    n_valid = max(int(valid.sum()), 1)

    def areas(mask):
        return {c: float(((mask == i) & valid).sum() * pixel_area_ha)
                for i, c in enumerate(classes) if c != "unknown"}

    score = model.change_map(before, after)
    if score is not None:
        # Strong embedding/spectral change counts even if the label stays the same
        # (e.g. new building on a "built_up" airport apron).
        changed = valid & (score >= thr)
    else:
        changed = valid & (before.mask != after.mask)

    trans: dict[str, float] = {}
    moved = changed & (before.mask != after.mask)
    if moved.any():
        pairs, counts = np.unique(
            np.stack([before.mask[moved], after.mask[moved]]), axis=1, return_counts=True)
        for (a, b), n in zip(pairs.T, counts):
            trans[f"{classes[a]}->{classes[b]}"] = float(n * pixel_area_ha)
    trans = dict(sorted(trans.items(), key=lambda kv: -kv[1]))

    regions = _regions(changed, before, after, score, pixel_area_ha, to_lonlat,
                       min_region_px, max_regions)

    # Objects in "after" that mostly overlap changed pixels = newly appeared.
    new_objects = []
    for d in after.detections:
        r0, c0, r1, c1 = d.bbox
        if changed[r0:r1, c0:c1].mean() > 0.5:
            new_objects.append({"label": d.label, "bbox_px": d.bbox,
                                "area_ha": d.area_px * pixel_area_ha})

    report = ChangeReport(
        class_area_before_ha=areas(before.mask),
        class_area_after_ha=areas(after.mask),
        transitions_ha=trans,
        changed_fraction=float(changed.sum() / n_valid),
        valid_fraction=float(valid.mean()),
        changed_area_ha=float(changed.sum() * pixel_area_ha),
        change_score_mean=float(score[valid].mean()) if score is not None and valid.any() else None,
        change_regions=regions,
        new_objects=new_objects,
    )
    return report, changed


def _regions(changed, before, after, score, pixel_area_ha, to_lonlat, min_px, max_n) -> list[dict]:
    """Connected blobs of change, largest first, with dominant before/after class."""
    try:
        from scipy import ndimage
    except ImportError:
        return []
    lab, n = ndimage.label(changed, structure=np.ones((3, 3)))
    if n == 0:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    out = []
    for i in np.argsort(-sizes)[:max_n]:
        if sizes[i] < min_px:
            break
        sel = lab == i + 1
        rows, cols = np.nonzero(sel)
        r, c = rows.mean(), cols.mean()
        b = np.bincount(before.mask[sel]).argmax()
        a = np.bincount(after.mask[sel]).argmax()
        reg = {
            "area_ha": float(sizes[i] * pixel_area_ha),
            "centroid_px": [round(float(r), 1), round(float(c), 1)],
            "bbox_px": [int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1],
            "from": before.classes[b], "to": after.classes[a],
            "score": float(score[sel].mean()) if score is not None else None,
        }
        if to_lonlat:
            lon, lat = to_lonlat(r, c)
            reg["lon"], reg["lat"] = round(lon, 6), round(lat, 6)
        out.append(reg)
    return out
