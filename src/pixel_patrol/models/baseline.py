"""Training-free baseline: rule-based land cover from spectral indices.

Lets the full pipeline run end-to-end before you have trained weights.
"""

from __future__ import annotations

import numpy as np

from pixel_patrol.models.base import ChangeModel, Detection, SegmentationResult


def _idx(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


class SpectralIndexModel(ChangeModel):
    required_bands = ["B03", "B04", "B08", "B11"]

    def __init__(self, ndvi_veg: float = 0.4, ndwi_water: float = 0.2, ndbi_built: float = 0.05,
                 min_object_px: int = 20):
        self.ndvi_veg, self.ndwi_water, self.ndbi_built = ndvi_veg, ndwi_water, ndbi_built
        self.min_object_px = min_object_px

    def segment(self, image: np.ndarray, bands: list[str]) -> SegmentationResult:
        g, r, nir, swir = (image[bands.index(b)] for b in self.required_bands)
        ndvi, ndwi, ndbi = _idx(nir, r), _idx(g, nir), _idx(swir, nir)

        mask = np.full(ndvi.shape, self.classes.index("bare_soil"), dtype=np.int16)
        mask[ndbi > self.ndbi_built] = self.classes.index("built_up")
        mask[ndvi > self.ndvi_veg] = self.classes.index("vegetation")
        mask[ndwi > self.ndwi_water] = self.classes.index("water")
        mask[np.isnan(ndvi)] = self.classes.index("unknown")

        feats = np.stack([ndvi, ndwi, ndbi], axis=-1)
        return SegmentationResult(mask=mask, classes=self.classes,
                                  detections=self._objects(mask), embeddings=np.nan_to_num(feats))

    def change_map(self, before, after):
        # Embeddings here are index values, so use absolute difference instead of cosine.
        d = np.abs(after.embeddings - before.embeddings).max(-1)
        return np.clip(d, 0, 1)

    def _objects(self, mask: np.ndarray) -> list[Detection]:
        try:
            from skimage.measure import label, regionprops
        except ImportError:
            return []
        dets = []
        for cls_name in ("built_up", "water"):
            lab = label(mask == self.classes.index(cls_name))
            for rp in regionprops(lab):
                if rp.area >= self.min_object_px:
                    dets.append(Detection(cls_name, 1.0, tuple(rp.bbox), int(rp.area)))
        return dets
