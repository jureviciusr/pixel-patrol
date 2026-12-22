"""Train the contrastive SAR encoder on cached Sentinel-1 downloads.

Every ``pixel-patrol`` run caches its downloads under ``outputs/<aoi>/raw``. This script
collects the Sentinel-1 files found there, builds view pairs (two halves of one month's
passes), trains :class:`~pixel_patrol.ml.contrastive.SarEncoder`, calibrates the change
thresholds on held-out pairs and writes a checkpoint::

    pixel-patrol-train --data outputs --output weights/sar_contrastive.pt
    pixel-patrol aoi.geojson --start 2021-01 --end 2022-02 --model weights/sar_contrastive.pt
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from pixel_patrol.ml.contrastive.checkpoint import Checkpoint, save_checkpoint
from pixel_patrol.ml.contrastive.encoder import EncoderConfig, SarEncoder
from pixel_patrol.ml.contrastive.loss import info_nce, sample_pixels
from pixel_patrol.ml.contrastive.pairs import (
    PairCrops,
    ViewPair,
    find_s1_downloads,
    pairs_from_downloads,
)

log = logging.getLogger(__name__)

# Share of no-change pixels allowed above the threshold (false alarm rate per pixel).
THRESHOLD_QUANTILES = {"normal": 0.995, "high": 0.98}


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyper-parameters.

    Attributes:
        epochs: Passes over ``crops_per_epoch`` random crops.
        batch_size: Crops per optimisation step.
        crop_px: Side of the square crops.
        crops_per_epoch: Random crops per epoch.
        learning_rate: Adam learning rate.
        temperature: InfoNCE temperature.
        spacing_px: Distance between the pixels compared in the loss.
        calibration_share: Share of the view pairs held out to calibrate thresholds.
        seed: Random seed.
        device: Torch device, or ``"auto"`` for CUDA when available.
    """

    epochs: int = 20
    batch_size: int = 16
    crop_px: int = 64
    crops_per_epoch: int = 1024
    learning_rate: float = 1e-3
    temperature: float = 0.1
    spacing_px: int = 8
    calibration_share: float = 0.1
    seed: int = 0
    device: str = "auto"

    @property
    def torch_device(self) -> str:
        """The device to train on."""
        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"


class ProjectionHead(nn.Module):
    """Small per-pixel MLP used only during training.

    The loss is computed on the head's output, so the encoder itself keeps information
    the loss would otherwise discard (a common trick from SimCLR).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Project ``(B, D, H, W)`` embeddings and normalise them to unit length."""
        return nn.functional.normalize(self.layers(embeddings), dim=1)


def train_encoder(
    pairs: list[ViewPair],
    config: TrainingConfig,
    encoder_config: EncoderConfig | None = None,
) -> tuple[SarEncoder, list[float]]:
    """Train an encoder on view pairs.

    Returns:
        The trained encoder (on the CPU, in eval mode) and the mean loss of every epoch.
    """
    _seed_everything(config.seed)
    device = config.torch_device
    encoder = SarEncoder(encoder_config).to(device)
    head = ProjectionHead(encoder.config.embedding_dim).to(device)
    parameters = [*encoder.parameters(), *head.parameters()]
    optimiser = torch.optim.Adam(parameters, lr=config.learning_rate)
    crops = PairCrops(pairs, config.crop_px, config.crops_per_epoch, seed=config.seed)
    loader = DataLoader(crops, batch_size=config.batch_size)
    generator = torch.Generator().manual_seed(config.seed)

    history = []
    for epoch in range(1, config.epochs + 1):
        encoder.train()
        head.train()
        losses = []
        for first, second in loader:
            projected_first = head(encoder(first.to(device)))
            projected_second = head(encoder(second.to(device)))
            anchors, positives = sample_pixels(
                projected_first, projected_second, config.spacing_px, generator
            )
            loss = info_nce(anchors, positives, config.temperature)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        log.info("Epoch %d/%d: loss %.4f", epoch, config.epochs, history[-1])
    return encoder.cpu().eval(), history


def calibrate_thresholds(
    encoder: SarEncoder,
    pairs: list[ViewPair],
    quantiles: dict[str, float] | None = None,
) -> dict[str, float]:
    """Distance thresholds from view pairs, where nothing really changed.

    A threshold at the 99.5% quantile means that 0.5% of no-change pixels exceed it.
    The analyses then only count clusters of such pixels that are larger than the
    month's own noise floor.
    """
    quantiles = quantiles or THRESHOLD_QUANTILES
    border = encoder.config.receptive_field_px // 2
    distances = []
    for pair in pairs:
        first, second = encoder.embed(pair.first), encoder.embed(pair.second)
        distance = 1.0 - (first * second).sum(axis=0)
        distances.append(distance[border:-border, border:-border].ravel())
    values = np.concatenate(distances)
    return {name: round(float(np.quantile(values, q)), 4) for name, q in quantiles.items()}


def split_for_calibration(
    pairs: list[ViewPair], share: float, seed: int
) -> tuple[list[ViewPair], list[ViewPair]]:
    """Split pairs into training and calibration pairs (both non-empty)."""
    if len(pairs) < 2:
        return pairs, pairs
    shuffled = pairs.copy()
    random.Random(seed).shuffle(shuffled)
    held_out = max(1, round(share * len(shuffled)))
    return shuffled[held_out:], shuffled[:held_out]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------- command line
def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``pixel-patrol-train``."""
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(
        prog="pixel-patrol-train",
        description="Train the contrastive SAR encoder on cached Sentinel-1 downloads.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("outputs"),
        help="directory searched for *_s1_*.nc downloads (default: outputs)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("weights/sar_contrastive.pt"),
        help="checkpoint to write (default: weights/sar_contrastive.pt)",
    )
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--crops-per-epoch", type=int, default=defaults.crops_per_epoch)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--device", default=defaults.device, help="cpu, cuda or auto")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("-v", "--verbose", action="store_true", help="log every epoch")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``pixel-patrol-train``; returns the process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        crops_per_epoch=args.crops_per_epoch,
        learning_rate=args.learning_rate,
        device=args.device,
        seed=args.seed,
    )
    downloads = find_s1_downloads(args.data)
    if not downloads:
        print(f"No Sentinel-1 downloads (*_s1_*.nc) found below {args.data}", file=sys.stderr)
        return 1
    pairs = pairs_from_downloads(downloads, min_size_px=config.crop_px)
    if not pairs:
        print("No month with enough Sentinel-1 passes to build training pairs", file=sys.stderr)
        return 1
    training_pairs, calibration_pairs = split_for_calibration(
        pairs, config.calibration_share, config.seed
    )
    print(f"Training on {len(training_pairs)} month pairs from {len(downloads)} downloads")
    encoder, history = train_encoder(training_pairs, config)
    thresholds = calibrate_thresholds(encoder, calibration_pairs)
    notes = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": asdict(config),
        "downloads": [path.name for path in downloads],
        "training_pairs": len(training_pairs),
        "calibration_pairs": len(calibration_pairs),
        "loss": history,
    }
    save_checkpoint(Checkpoint(encoder, thresholds, notes), args.output)
    print(f"Final loss {history[-1]:.4f}; thresholds {thresholds}")
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
