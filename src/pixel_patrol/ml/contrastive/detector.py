"""Change detection with a trained contrastive encoder."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pixel_patrol.analysis.change import ChangeMap, RadarDifferenceDetector, Sensitivity
from pixel_patrol.analysis.radar import split_by_track
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.ml.contrastive.checkpoint import load_checkpoint
from pixel_patrol.ml.contrastive.encoder import SarEncoder, encoder_input


@dataclass
class ContrastiveDetector:
    """Change score = distance between the embeddings of the two periods.

    Each period is embedded per orbit track (the viewing geometry must match) and the
    cosine distances are averaged over the tracks both periods share. Because the encoder
    was trained to ignore speckle, weather and moisture, a large distance means the
    *structure* of the place changed.

    The direction (more or less radar return) and the dB values shown in reports come from
    the classic detector, computed alongside.

    Attributes:
        encoder: The trained encoder.
        thresholds: Distance that counts as change, per sensitivity.
        device: Torch device to run on.
    """

    encoder: SarEncoder
    thresholds: dict[str, float]
    device: str = "cpu"
    name: str = "contrastive"
    unit: str = ""
    classic: RadarDifferenceDetector = field(default_factory=RadarDifferenceDetector)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> ContrastiveDetector:
        """Detector from a checkpoint written by ``pixel-patrol-train``."""
        checkpoint = load_checkpoint(path, device)
        return cls(checkpoint.encoder, checkpoint.thresholds, device, name=f"model-{path.stem}")

    @property
    def border_px(self) -> int:
        """Half the encoder's receptive field, or the classic border if that is wider."""
        return max(self.encoder.config.receptive_field_px // 2, self.classic.border_px)

    def threshold(self, sensitivity: Sensitivity) -> float:
        """The calibrated distance threshold."""
        return self.thresholds[sensitivity]

    def compare(self, before: ImageStack, after: ImageStack, valid: np.ndarray) -> ChangeMap:
        """Embedding distance, split into increase and decrease by the dB change."""
        distance = self.distance(before, after)
        distance[~valid] = 0.0
        reference = self.classic.compare(before, after, valid)
        brighter = reference.increase >= reference.decrease
        return ChangeMap(
            increase=np.where(brighter, distance, 0.0),
            decrease=np.where(brighter, 0.0, distance),
            vv_db=reference.vv_db,
            vh_db=reference.vh_db,
        )

    def distance(self, before: ImageStack, after: ImageStack) -> np.ndarray:
        """``(H, W)`` cosine distance (0 to 2) between the embeddings of the two periods."""
        tracks_before, tracks_after = split_by_track(before), split_by_track(after)
        shared = sorted(set(tracks_before) & set(tracks_after))
        pairs = [(tracks_before[t], tracks_after[t]) for t in shared] or [(before, after)]
        distances = [
            1.0 - (self._embed(first) * self._embed(second)).sum(axis=0) for first, second in pairs
        ]
        return np.mean(distances, axis=0)

    def _embed(self, s1: ImageStack) -> np.ndarray:
        return self.encoder.embed(encoder_input(s1), self.device)
