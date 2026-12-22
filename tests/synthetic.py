"""Synthetic Sentinel-1/2 stacks for tests: speckled fields with objects added on purpose."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta

import numpy as np

from pixel_patrol.data.sentinel import S2_BANDS
from pixel_patrol.data.stack import ImageStack

PIXEL_M = 10.0
DbEffect = Callable[[date], float]


def radar_stack(
    dates: list[date],
    shape: tuple[int, int] = (70, 70),
    effects: list[tuple[DbEffect, slice, slice]] | None = None,
    speckle_db: float = 2.0,
    seed: int = 0,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    crs: str | None = None,
) -> ImageStack:
    """A -15 dB field with Gaussian speckle; each effect adds ``effect(date)`` dB to a box."""
    rng = np.random.default_rng(seed)
    height, width = shape
    db = -15 + rng.normal(0, speckle_db, (len(dates), height, width))
    for effect, rows, cols in effects or []:
        for index, day in enumerate(dates):
            db[index, rows, cols] += effect(day)
    vv = 10 ** (db / 10)
    data = np.stack([vv, vv / 5], axis=-1).astype(np.float32)
    x = np.arange(width) * PIXEL_M if x is None else x
    y = -np.arange(height) * PIXEL_M if y is None else y
    return ImageStack(data, dates, ["VV", "VH"], x, y, crs)


def optical_stack(
    dates: list[date],
    shape: tuple[int, int] = (70, 70),
    seed: int = 0,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    crs: str | None = None,
) -> ImageStack:
    """Cloud-free vegetated scenes with all bands of ``S2_BANDS``."""
    rng = np.random.default_rng(seed)
    height, width = shape
    base = {"B04": 400.0, "B02": 300.0, "B03": 500.0, "B08": 3000.0, "B11": 1500.0}
    data = np.stack(
        [
            base.get(band, 1000.0) + rng.normal(0, 30, (len(dates), height, width))
            for band in S2_BANDS
        ],
        axis=-1,
    ).astype(np.float32)
    x = np.arange(width) * PIXEL_M if x is None else x
    y = -np.arange(height) * PIXEL_M if y is None else y
    return ImageStack(data, dates, list(S2_BANDS), x, y, crs)


def every(days: int, start: date, count: int) -> list[date]:
    """``count`` dates ``days`` apart from ``start``."""
    return [start + timedelta(days=days * i) for i in range(count)]


def step(on: date, db: float, off: date | None = None) -> DbEffect:
    """``db`` from ``on`` (until ``off``, inclusive), else 0."""
    return lambda day: db if on <= day and (off is None or day <= off) else 0.0
