"""Compare before/after segmentation results and quantify change."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import xarray as xr

from pixel_patrol.models.base import ChangeModel, SegmentationResult

PIXEL_AREA_HA = 0.01  # 10 m x 10 m


def dataset_to_array(ds: xr.Dataset, bands: list[str]) -> np.ndarray:
    """openEO netCDF (one var per band) -> (C, H, W) float32. Drops a leftover t dim if size 1."""
    arrs = []
    for b in bands:
        da = ds[b]
        if "t" in da.dims:
            da = da.median("t") if da.sizes["t"] > 1 else da.isel(t=0)
        arrs.append(da.values.astype(np.float32))
    return np.stack(arrs)


@dataclass
class ChangeReport:
    class_area_before_ha: dict[str, float]
    class_area_after_ha: dict[str, float]
    transitions_ha: dict[str, float]          # "vegetation->built_up": 1.2
    changed_fraction: float
    valid_fraction: float
    change_score_mean: float | None = None
    new_objects: list[dict] = field(default_factory=list)


def compare(model: ChangeModel, before: SegmentationResult, after: SegmentationResult,
            score_threshold: float = 0.3) -> tuple[ChangeReport, np.ndarray]:
    classes = before.classes
    unknown = classes.index("unknown") if "unknown" in classes else -1
    valid = (before.mask != unknown) & (after.mask != unknown)
    n_valid = max(int(valid.sum()), 1)

    def areas(mask):
        return {c: float(((mask == i) & valid).sum() * PIXEL_AREA_HA)
                for i, c in enumerate(classes) if c != "unknown"}

    changed = valid & (before.mask != after.mask)
    score = model.change_map(before, after)
    if score is not None:
        changed &= score >= score_threshold  # suppress label flicker with low spectral change

    trans: dict[str, float] = {}
    pairs, counts = np.unique(
        np.stack([before.mask[changed], after.mask[changed]]), axis=1, return_counts=True)
    for (a, b), n in zip(pairs.T, counts):
        trans[f"{classes[a]}->{classes[b]}"] = float(n * PIXEL_AREA_HA)
    trans = dict(sorted(trans.items(), key=lambda kv: -kv[1]))

    # Objects in "after" that mostly overlap changed pixels = newly appeared.
    new_objects = []
    for d in after.detections:
        r0, c0, r1, c1 = d.bbox
        if changed[r0:r1, c0:c1].mean() > 0.5:
            new_objects.append({"label": d.label, "bbox_px": d.bbox,
                                "area_ha": d.area_px * PIXEL_AREA_HA})

    report = ChangeReport(
        class_area_before_ha=areas(before.mask),
        class_area_after_ha=areas(after.mask),
        transitions_ha=trans,
        changed_fraction=float(changed.sum() / n_valid),
        valid_fraction=float(valid.mean()),
        change_score_mean=float(score[valid].mean()) if score is not None else None,
        new_objects=new_objects,
    )
    return report, changed
