"""Your own trained segmentation model (PyTorch). Expects a TorchScript or state-dict checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pixel_patrol.models.base import ChangeModel, SegmentationResult


class CustomSegmentationModel(ChangeModel):
    def __init__(self, weights: Path | None = None, device: str = "cpu",
                 classes: list[str] | None = None, bands: list[str] | None = None,
                 tile: int = 256):
        import torch

        if weights is None:
            raise ValueError("custom model requires model.weights")
        self.torch, self.device, self.tile = torch, device, tile
        if classes:
            self.classes = classes
        self.required_bands = bands
        # TorchScript is the simplest portable format: torch.jit.script(model).save("model.pt")
        self.net = torch.jit.load(str(weights), map_location=device).eval()

    def segment(self, image: np.ndarray, bands: list[str]) -> SegmentationResult:
        torch = self.torch
        if self.required_bands:
            image = image[[bands.index(b) for b in self.required_bands]]
        x = np.nan_to_num(image, nan=0.0).astype(np.float32) / 10000.0  # L2A scale
        _, h, w = x.shape
        logits_full = None
        # Simple non-overlapping tiling; replace with overlap + blending if needed.
        with torch.no_grad():
            for r in range(0, h, self.tile):
                for col in range(0, w, self.tile):
                    patch = torch.from_numpy(x[:, r:r + self.tile, col:col + self.tile])[None]
                    out = self.net(patch.to(self.device))[0].cpu().numpy()  # (K, h, w)
                    if logits_full is None:
                        logits_full = np.zeros((out.shape[0], h, w), np.float32)
                    logits_full[:, r:r + out.shape[1], col:col + out.shape[2]] = out
        mask = logits_full.argmax(0).astype(np.int16)
        mask[np.isnan(image).all(0)] = 0
        return SegmentationResult(mask=mask, classes=self.classes,
                                  embeddings=np.moveaxis(logits_full, 0, -1))
