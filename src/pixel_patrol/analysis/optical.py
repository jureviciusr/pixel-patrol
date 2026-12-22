"""Sentinel-2 optical checks: does a radar change also show in the optical images?

Radar finds where new reflectors appeared. Optical images can confirm that the surface
looks different there. Rows of vehicles, tents or containers create a fine-grained,
high-contrast texture, while fields, forest canopy and snow are smooth.

The texture of a zone is always measured relative to a ring around it in the same scene,
so differences in snow, season and illumination between scenes cancel out.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
from scipy import ndimage

from pixel_patrol.data.stack import ImageStack
from pixel_patrol.data.timeline import TimeWindow

VISIBLE_BANDS = ("B02", "B03", "B04")
TRUE_COLOUR_BANDS = ("B04", "B03", "B02")


class OpticalStatus(str, Enum):
    """Outcome of an optical check."""

    CONFIRMED = "confirmed"
    NO_VISIBLE_CHANGE = "no visible change"
    NO_CLEAR_IMAGE = "no clear image"


@dataclass(frozen=True)
class OpticalParams:
    """Thresholds of the optical check.

    Attributes:
        min_clear: Share of the area that must be cloud-free for a scene to be used.
        confirm_ratio: The zone/ring texture ratio must grow by this factor compared with
            before the change (or shrink by it, for removals) to confirm the change.
        min_texture_ratio: For an increase, the zone must also be this much more textured
            than its ring.
        ring_px: Inner and outer distance of the comparison ring around the zone.
    """

    min_clear: float = 0.6
    confirm_ratio: float = 1.3
    min_texture_ratio: float = 1.2
    ring_px: tuple[int, int] = (2, 12)


@dataclass(frozen=True)
class OpticalCheck:
    """Result of checking one zone in one month.

    Attributes:
        status: Confirmed, no visible change, or no clear image.
        score: Texture ratio now divided by texture ratio before (None without images).
        texture_now: Zone/ring texture ratio in the clearest scene of the month.
        texture_before: Median zone/ring texture ratio in the scenes before.
        snow: Whether the scene of the month is snow covered.
        date_now: Date of the scene of the month.
        reference: Which scenes were used as "before".
    """

    status: OpticalStatus
    score: float | None = None
    texture_now: float | None = None
    texture_before: float | None = None
    snow: bool | None = None
    date_now: str | None = None
    reference: str | None = None

    @property
    def tested(self) -> bool:
        """Whether there were clear images to test with."""
        return self.status != OpticalStatus.NO_CLEAR_IMAGE


def clearest_scene(s2: ImageStack | None, region: np.ndarray, min_clear: float) -> int | None:
    """Index of the scene with the most cloud-free pixels in ``region``.

    Returns None if no scene is at least ``min_clear`` cloud-free there.
    """
    if s2 is None or not s2.dates or not region.any():
        return None
    clear_share = np.array([s2.valid[t][region].mean() for t in range(len(s2.dates))])
    best = int(np.argmax(clear_share))
    return best if clear_share[best] >= min_clear else None


def texture(visible: np.ndarray) -> np.ndarray:
    """Local contrast of brightness: 3x3 standard deviation divided by the mean.

    Args:
        visible: ``(H, W, C)`` reflectance of the visible bands.
    """
    brightness = np.nan_to_num(visible.mean(axis=-1))
    mean = ndimage.uniform_filter(brightness, 3)
    variance = ndimage.uniform_filter(brightness * brightness, 3) - mean * mean
    return np.sqrt(np.clip(variance, 0, None)) / (mean + 50.0)


def is_snowy(s2: ImageStack, index: int, region: np.ndarray) -> bool:
    """Whether most of ``region`` is snow covered (normalised difference snow index > 0.4)."""
    green, swir = s2.band("B03")[index], s2.band("B11")[index]
    with np.errstate(divide="ignore", invalid="ignore"):
        snow_index = (green - swir) / (green + swir)
    return bool(np.nanmean(snow_index[region] > 0.4) > 0.5)


def texture_ratio(
    s2: ImageStack, index: int, zone: np.ndarray, ring: np.ndarray, min_clear: float
) -> float | None:
    """Median texture inside ``zone`` divided by the median texture in ``ring``.

    Returns None if either area is less than ``min_clear`` cloud-free.
    """
    visible = s2.image(index, VISIBLE_BANDS)
    clear = np.isfinite(visible).all(axis=-1)
    if clear[zone].mean() < min_clear or clear[ring].mean() < min_clear:
        return None
    values = texture(visible)
    zone_texture = np.median(values[zone & clear])
    ring_texture = np.median(values[ring & clear])
    return float(zone_texture / (ring_texture + 1e-6))


def check_zone(
    s2: ImageStack,
    month: TimeWindow,
    before: TimeWindow,
    zone: np.ndarray,
    other_zones: np.ndarray,
    expect: Literal["more", "less"],
    params: OpticalParams | None = None,
) -> OpticalCheck:
    """Compare a zone's texture in ``month`` with the scenes in ``before``.

    Args:
        s2: Sentinel-2 scenes covering both periods.
        month: The month the radar change was seen.
        before: Period before the zone became active, used as the reference.
        zone: ``(H, W)`` mask of the zone.
        other_zones: Mask of all other zones, left out of the comparison ring.
        expect: ``"more"`` for new objects (texture should grow), ``"less"`` for removed
            ones (texture should drop).
        params: Thresholds; defaults to :class:`OpticalParams`.
    """
    params = params or OpticalParams()
    inner, outer = params.ring_px
    surroundings = ndimage.binary_dilation(zone, iterations=outer)
    ring = surroundings & ~ndimage.binary_dilation(zone, iterations=inner) & ~other_zones

    now = s2.subset(month)
    index = clearest_scene(now, surroundings, params.min_clear)
    if index is None:
        return OpticalCheck(OpticalStatus.NO_CLEAR_IMAGE)
    date_now = str(now.dates[index])
    ratio_now = texture_ratio(now, index, zone, ring, params.min_clear)
    snow_now = is_snowy(now, index, surroundings)

    reference = _reference_ratios(s2.subset(before), zone, ring, surroundings, snow_now, params)
    if ratio_now is None or not reference:
        return OpticalCheck(OpticalStatus.NO_CLEAR_IMAGE, date_now=date_now)
    ratio_before = float(np.median(reference))
    score = ratio_now / max(ratio_before, 1e-6)
    if expect == "more":
        confirmed = score >= params.confirm_ratio and ratio_now >= params.min_texture_ratio
    else:
        confirmed = score <= 1 / params.confirm_ratio
    return OpticalCheck(
        status=OpticalStatus.CONFIRMED if confirmed else OpticalStatus.NO_VISIBLE_CHANGE,
        score=round(score, 2),
        texture_now=round(ratio_now, 2),
        texture_before=round(ratio_before, 2),
        snow=snow_now,
        date_now=date_now,
        reference=f"{len(reference)} scenes {before}",
    )


def _reference_ratios(
    before: ImageStack,
    zone: np.ndarray,
    ring: np.ndarray,
    surroundings: np.ndarray,
    snow_now: bool,
    params: OpticalParams,
) -> list[float]:
    """Texture ratios of all usable "before" scenes, preferring the same snow condition."""
    usable = []
    for index in range(len(before.dates)):
        ratio = texture_ratio(before, index, zone, ring, params.min_clear)
        if ratio is not None:
            usable.append((ratio, is_snowy(before, index, surroundings)))
    same_snow = [ratio for ratio, snowy in usable if snowy == snow_now]
    return same_snow or [ratio for ratio, _ in usable]
