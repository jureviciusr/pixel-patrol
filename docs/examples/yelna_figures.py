"""Make the README example figures for the Yelnya build-up (winter 2021/22).

The script runs the build-up analysis on cached downloads and draws radar (SAR) and optical
(EO) images side by side, before and after, with the detected zones outlined. It needs the
cached files in ``outputs/yelna/raw/`` (it downloads them otherwise, which needs openEO
credentials)::

    python docs/examples/yelna_figures.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from shapely.geometry import box

from pixel_patrol.analysis import buildup
from pixel_patrol.analysis.change import RadarDifferenceDetector
from pixel_patrol.analysis.optical import TRUE_COLOUR_BANDS, clearest_scene
from pixel_patrol.data.aoi import AOI
from pixel_patrol.data.sentinel import SentinelClient
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.data.timeline import TimeWindow, month_window, month_windows, quarter_windows
from pixel_patrol.report import style
from pixel_patrol.report.buildup import figure_monthly_chart
from pixel_patrol.settings import OpenEOSettings

CACHE_DIR = Path("outputs/yelna/raw")
IMAGE_DIR = Path("docs/images")
# The cached downloads cover about 3 x 3 km south of Yelnya, Smolensk region.
AREA = AOI(box(33.150, 54.590, 33.200, 54.620), name="yelna")
BEFORE, AFTER = date(2021, 1, 1), date(2022, 1, 1)
CLOSE_UPS = ("1", "3", "4")  # zone ids, see the analysis summary
ZONE_COLOUR = "#ff3b30"


def load_stacks() -> tuple[ImageStack, ImageStack]:
    """Sentinel-1 and Sentinel-2 from January 2020 to February 2022."""
    client = SentinelClient(OpenEOSettings.from_environment(), CACHE_DIR)
    quarters = quarter_windows(date(2020, 1, 1), date(2022, 2, 28))
    s1 = ImageStack.concat([client.fetch_s1(AREA, quarter) for quarter in quarters])
    s2 = ImageStack.concat(
        [client.fetch_s2(AREA, q, max_cloud_cover=100, mask_snow=False) for q in quarters]
    )
    return s1, s2.align_to(s1)


def radar_image(s1: ImageStack, month: TimeWindow) -> np.ndarray:
    """Median VH backscatter of a month as grey values (-28 to -8 dB)."""
    linear = np.nan_to_num(s1.subset(month).median("VH"), nan=1e-6)
    return np.clip((10 * np.log10(np.maximum(linear, 1e-6)) + 28) / 20, 0, 1)


def optical_image(s2: ImageStack, month: TimeWindow) -> tuple[np.ndarray, date]:
    """The clearest true-colour scene of a month, and its date."""
    scenes = s2.subset(month)
    index = clearest_scene(scenes, np.ones(scenes.shape, bool), min_clear=0.0)
    if index is None:
        raise ValueError(f"No Sentinel-2 scene in {month}")
    return style.stretch(scenes.image(index, TRUE_COLOUR_BANDS)), scenes.dates[index]


def outline_zones(axes: Axes, zones: list[buildup.Zone], window: tuple[slice, slice]) -> None:
    """Draw the zones, numbered, on a panel that shows ``window`` of the grid."""
    for zone in zones:
        mask = zone.mask[window]
        if not mask.any():
            continue
        axes.contour(mask, [0.5], colors=[ZONE_COLOUR], linewidths=1.6)
        rows, cols = np.nonzero(mask)
        axes.text(
            cols.max() + 2,
            rows.min(),
            zone.id,
            color="white",
            fontsize=10,
            fontweight="bold",
            bbox={"facecolor": ZONE_COLOUR, "pad": 1.5, "lw": 0},
        )


def figure_overview(s1: ImageStack, s2: ImageStack, result: buildup.BuildupResult) -> Figure:
    """Radar on top, optical below; January 2021 on the left, January 2022 on the right."""
    zones = [zone for zone in result.zones if zone.kind == "more"]
    whole = (slice(None), slice(None))
    figure = Figure(figsize=(12, 13.2))
    grid = figure.subplots(2, 2)
    for column, first_day in enumerate((BEFORE, AFTER)):
        month = month_window(first_day)
        radar_axes, optical_axes = grid[0, column], grid[1, column]
        radar_axes.imshow(radar_image(s1, month), cmap="gray")
        radar_axes.set_title(f"Radar (Sentinel-1 VH), {first_day:%B %Y}", fontsize=12)
        image, day = optical_image(s2, month)
        optical_axes.imshow(image)
        optical_axes.set_title(f"Optical (Sentinel-2), {day:%d %B %Y}", fontsize=12)
        if first_day == AFTER:
            outline_zones(radar_axes, zones, whole)
            outline_zones(optical_axes, zones, whole)
        style.no_ticks(radar_axes)
        style.no_ticks(optical_axes)
    figure.suptitle(
        "Yelnya, 3 x 3 km: new radar-bright zones in January 2022 (red) against January 2021",
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))  # leave room for the title
    return figure


def figure_close_ups(s1: ImageStack, s2: ImageStack, result: buildup.BuildupResult) -> Figure:
    """One row per zone: radar before and after, optical before and after."""
    zones = {zone.id: zone for zone in result.zones if zone.kind == "more"}
    figure = Figure(figsize=(12, 3.3 * len(CLOSE_UPS)))
    grid = figure.subplots(len(CLOSE_UPS), 4, squeeze=False)
    for row, zone_id in enumerate(CLOSE_UPS):
        zone = zones[zone_id]
        window = _around(zone, s1.shape, pad=20)
        months = (month_window(BEFORE), month_window(AFTER))
        images = [radar_image(s1, month)[window] for month in months]
        dated = [optical_image(s2, month) for month in months]
        images += [image[window] for image, _ in dated]
        titles = [f"Radar {months[0].start:%b %Y}", f"Radar {months[1].start:%b %Y}"]
        titles += [f"Optical {day:%d %b %Y}" for _, day in dated]
        for column, (image, title) in enumerate(zip(images, titles, strict=True)):
            axes = grid[row, column]
            axes.imshow(image, cmap="gray" if image.ndim == 2 else None)
            axes.contour(zone.mask[window], [0.5], colors=[ZONE_COLOUR], linewidths=1.4)
            axes.set_title(title, fontsize=10)
            style.no_ticks(axes)
        confirmed = "optical confirms" if zone.optical_confirmed else "not confirmed by optical"
        grid[row, 0].set_ylabel(f"Zone {zone.id}: {zone.area_ha} ha\n{confirmed}", fontsize=10)
    figure.tight_layout()
    return figure


def _around(zone: buildup.Zone, shape: tuple[int, int], pad: int) -> tuple[slice, slice]:
    row0, col0, row1, col1 = zone.bbox
    height, width = shape
    return (
        slice(max(row0 - pad, 0), min(row1 + pad, height)),
        slice(max(col0 - pad, 0), min(col1 + pad, width)),
    )


def save_jpeg(figure: Figure, path: Path) -> None:
    """Save a figure of satellite images; JPEG keeps them far smaller than PNG."""
    figure.savefig(path, format="jpg", dpi=100, pil_kwargs={"quality": 85})


def main() -> None:
    """Run the analysis and write the figures."""
    s1, s2 = load_stacks()
    months = month_windows(date(2021, 1, 1), date(2022, 2, 1))
    detector = RadarDifferenceDetector()
    result = buildup.analyse_with_fallback(
        s1, s2, months, detector, baseline="previous_year", scan="normal"
    )
    print(result.verdict.headline)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    save_jpeg(figure_overview(s1, s2, result), IMAGE_DIR / "yelna_overview.jpg")
    save_jpeg(figure_close_ups(s1, s2, result), IMAGE_DIR / "yelna_zones.jpg")
    (IMAGE_DIR / "yelna_chart.png").write_bytes(figure_monthly_chart(result))
    print(f"Wrote figures to {IMAGE_DIR}")


if __name__ == "__main__":
    main()
