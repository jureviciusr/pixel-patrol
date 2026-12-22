"""Save and load trained encoders together with their calibrated thresholds."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from pixel_patrol.ml.contrastive.encoder import EncoderConfig, SarEncoder

CHECKPOINT_FORMAT = "pixel-patrol/sar-contrastive"
CHECKPOINT_VERSION = 1


@dataclass
class Checkpoint:
    """A trained encoder ready for change detection.

    Attributes:
        encoder: The trained network.
        thresholds: Embedding distance that counts as change, per sensitivity
            (``"normal"`` and ``"high"``), calibrated on training pairs without change.
        training: Free-form notes about the training run (data, epochs, ...).
    """

    encoder: SarEncoder
    thresholds: dict[str, float]
    training: dict[str, Any] = field(default_factory=dict)


def save_checkpoint(checkpoint: Checkpoint, path: Path) -> None:
    """Write a checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "encoder": asdict(checkpoint.encoder.config),
            "state_dict": checkpoint.encoder.state_dict(),
            "thresholds": checkpoint.thresholds,
            "training": checkpoint.training,
        },
        path,
    )


def load_checkpoint(path: Path, device: str = "cpu") -> Checkpoint:
    """Read a checkpoint written by :func:`save_checkpoint`.

    Raises:
        ValueError: If the file is not a pixel-patrol contrastive checkpoint.
    """
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    if data.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"{path} has checkpoint version {data.get('version')}, "
            f"this pixel-patrol reads version {CHECKPOINT_VERSION}"
        )
    settings = dict(data["encoder"])
    settings["dilations"] = tuple(settings["dilations"])
    encoder = SarEncoder(EncoderConfig(**settings))
    encoder.load_state_dict(data["state_dict"])
    encoder.to(device).eval()
    return Checkpoint(encoder, dict(data["thresholds"]), dict(data.get("training", {})))
