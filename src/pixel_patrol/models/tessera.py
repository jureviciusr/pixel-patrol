"""Adapter for the Tessera foundation model (https://github.com/ucam-eo/tessera).

Tessera produces per-pixel embeddings from S1/S2 *time series*. Plan:
  1. Encode the before/after time series into per-pixel embeddings (frozen backbone).
  2. A light head (trained by you) maps embeddings -> classes for segmentation.
  3. Change score = embedding distance between periods (see ChangeModel.change_map).

TODO: wire in the actual Tessera encoder once weights / package are available locally.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pixel_patrol.models.base import ChangeModel, SegmentationResult

# Tessera's S2 input bands (verify against the checkpoint you use).
TESSERA_S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]


class TesseraModel(ChangeModel):
    required_bands = TESSERA_S2_BANDS

    def __init__(self, weights: Path | None = None, device: str = "cpu",
                 head_weights: str | None = None, classes: list[str] | None = None):
        import torch  # noqa: F401  (optional dependency: pip install .[ml])

        self.device = device
        if classes:
            self.classes = classes
        self.encoder = self._load_encoder(weights)
        self.head = self._load_head(head_weights)

    def _load_encoder(self, weights: Path | None):
        if weights is None:
            raise ValueError("Tessera requires model.weights pointing to a checkpoint")
        # TODO: import tessera encoder class and load the state dict:
        #   model = TesseraEncoder(...); model.load_state_dict(torch.load(weights)); model.eval()
        raise NotImplementedError("Hook up the Tessera encoder here")

    def _load_head(self, head_weights: str | None):
        # TODO: e.g. torch.nn.Conv2d(embed_dim, len(self.classes), 1) loaded from head_weights
        return None

    def encode(self, series: np.ndarray, doy: np.ndarray) -> np.ndarray:
        """series: (T, C, H, W), doy: (T,) day-of-year -> (H, W, D) embeddings."""
        raise NotImplementedError

    def segment(self, image: np.ndarray, bands: list[str]) -> SegmentationResult:
        # image may be (C,H,W) composite or (T,C,H,W) series; Tessera wants the series.
        raise NotImplementedError
