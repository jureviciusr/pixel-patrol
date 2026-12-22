"""Training data for the contrastive encoder: two views of the same place and month.

A positive pair is the median of the odd and of the even passes of one month (within each
orbit track, see :func:`pixel_patrol.analysis.radar.interleaved_halves`). Both views show
the same objects and structures; they differ only in speckle, weather and moisture, which
is exactly what the encoder should learn to ignore. Random crops of different places are
the negatives.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

from pixel_patrol.analysis.radar import interleaved_halves
from pixel_patrol.data.sentinel import S1_BANDS
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.data.timeline import month_windows
from pixel_patrol.ml.contrastive.encoder import encoder_input

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ViewPair:
    """Two ``(2, H, W)`` encoder inputs of the same place and month.

    Attributes:
        first: Median of the first half of the passes.
        second: Median of the other half.
        source: Where the pair comes from, for logs.
    """

    first: np.ndarray
    second: np.ndarray
    source: str


def find_s1_downloads(data_dir: Path) -> list[Path]:
    """Cached Sentinel-1 downloads (``*_s1_*.nc``) anywhere below ``data_dir``."""
    return sorted(Path(data_dir).rglob("*_s1_*.nc"))


def load_s1(path: Path) -> ImageStack:
    """Read one cached Sentinel-1 download."""
    with xr.open_dataset(path) as dataset:
        return ImageStack.from_dataset(dataset, S1_BANDS)


def month_pairs(s1: ImageStack, source: str = "", min_size_px: int = 32) -> list[ViewPair]:
    """One view pair per month with enough passes to split in two."""
    if not s1.dates or min(s1.shape) < min_size_px:
        return []
    pairs = []
    for month in month_windows(s1.dates[0], s1.dates[-1]):
        halves = interleaved_halves(s1.subset(month))
        if halves is not None:
            first, second = halves
            label = f"{source} {month.start:%Y-%m}".strip()
            pairs.append(ViewPair(encoder_input(first), encoder_input(second), label))
    return pairs


def pairs_from_downloads(paths: list[Path], min_size_px: int = 32) -> list[ViewPair]:
    """All monthly view pairs of a list of cached Sentinel-1 downloads."""
    pairs = []
    for path in paths:
        found = month_pairs(load_s1(path), path.stem, min_size_px)
        log.info("%s: %d month pairs", path.name, len(found))
        pairs += found
    return pairs


class PairCrops(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Random, augmented crops of the view pairs.

    Both views get the same crop, flip and rotation, so pixel ``(r, c)`` of one view shows
    the same place as pixel ``(r, c)`` of the other. Each view then gets its own speckle-like
    noise and overall brightness offset, which the encoder must learn to ignore.

    Args:
        pairs: The view pairs.
        crop_px: Side of the square crops.
        crops_per_epoch: Length of the dataset (crops are drawn at random).
        noise: Standard deviation of the added noise, in normalised units.
        offset: Largest overall offset added to a view, in normalised units.
        seed: Random seed.
    """

    def __init__(
        self,
        pairs: list[ViewPair],
        crop_px: int = 64,
        crops_per_epoch: int = 1024,
        noise: float = 0.1,
        offset: float = 0.2,
        seed: int = 0,
    ) -> None:
        usable = [p for p in pairs if min(p.first.shape[1:]) >= crop_px]
        if not usable:
            raise ValueError(f"No training image is at least {crop_px} x {crop_px} pixels")
        self.pairs = usable
        self.crop_px = crop_px
        self.crops_per_epoch = crops_per_epoch
        self.noise = noise
        self.offset = offset
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.crops_per_epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[self.rng.integers(len(self.pairs))]
        height, width = pair.first.shape[1:]
        row = self.rng.integers(height - self.crop_px + 1)
        col = self.rng.integers(width - self.crop_px + 1)
        window = np.s_[:, row : row + self.crop_px, col : col + self.crop_px]
        first, second = pair.first[window], pair.second[window]

        turns, flip = int(self.rng.integers(4)), bool(self.rng.integers(2))
        first, second = (_rotate_and_flip(view, turns, flip) for view in (first, second))
        return self._perturb(first), self._perturb(second)

    def _perturb(self, view: np.ndarray) -> torch.Tensor:
        noise = self.rng.normal(0.0, self.noise, view.shape)
        offset = self.rng.uniform(-self.offset, self.offset, (view.shape[0], 1, 1))
        return torch.from_numpy((view + noise + offset).astype(np.float32))


def _rotate_and_flip(view: np.ndarray, turns: int, flip: bool) -> np.ndarray:
    view = np.rot90(view, turns, axes=(1, 2))
    if flip:
        view = view[:, :, ::-1]
    return np.ascontiguousarray(view)
