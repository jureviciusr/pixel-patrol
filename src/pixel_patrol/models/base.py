"""Model interface. Every backbone (baseline, Tessera, your own) implements this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pixel_patrol.data.stack import ImageStack

# Default land-cover classes; override in your model if you train with a different scheme.
DEFAULT_CLASSES = ["unknown", "water", "vegetation", "bare_soil", "built_up", "cloud"]


@dataclass
class Detection:
    """A single detected object/region."""
    label: str
    score: float
    bbox: tuple[int, int, int, int]  # (row_min, col_min, row_max, col_max) in pixels
    area_px: int


@dataclass
class SegmentationResult:
    mask: np.ndarray                 # (H, W) int class ids
    classes: list[str]
    detections: list[Detection] = field(default_factory=list)
    embeddings: np.ndarray | None = None  # optional (H, W, D) per-pixel features


class ChangeModel(ABC):
    classes: list[str] = DEFAULT_CLASSES
    required_bands: list[str] | None = None  # None = accepts whatever is passed
    # How to choose the reference period when Settings.comparison == "auto".
    preferred_comparison: str = "split"
    # Minimum change_map score for a pixel to count as changed.
    change_threshold: float = 0.3

    @abstractmethod
    def segment(self, image: np.ndarray, bands: list[str]) -> SegmentationResult:
        """image: (C, H, W) float32 reflectance, NaN where masked."""

    def segment_pair(
        self, before: ImageStack, after: ImageStack
    ) -> tuple[SegmentationResult, SegmentationResult]:
        """Segment both periods. Default: median composite of each -> segment().

        Time-series models (Tessera) override this to use the full stacks and to
        share state between periods (e.g. one clustering fitted on both).
        """
        return (self.segment(before.composite(), before.bands),
                self.segment(after.composite(), after.bands))

    def change_map(
        self, before: SegmentationResult, after: SegmentationResult
    ) -> np.ndarray | None:
        """Optional: per-pixel change score in [0, 1] (e.g. embedding distance).

        Default None -> change is derived from mask differences only.
        """
        if before.embeddings is None or after.embeddings is None:
            return None
        a, b = before.embeddings, after.embeddings
        cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)
        return np.clip((1 - cos) / 2, 0, 1)
