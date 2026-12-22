"""Locator map: where on Earth is the AOI?

Two panels: a continent view with a box around the regional view, and the regional view
with nearby cities. Uses the bundled Natural Earth data, so it works offline.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from shapely.geometry import Point, box, shape
from shapely.geometry.base import BaseGeometry

from pixel_patrol.report.style import MUTED, TEXT, no_ticks, to_png

BASEMAP_DIR = Path(__file__).resolve().parent.parent / "data" / "basemap"
EARTH_RADIUS_KM = 6371.0
# Half width and half height of the two panels, in degrees.
CONTINENT_SPAN = (40.0, 22.0)
REGION_SPAN = (6.0, 3.5)
COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


@dataclass(frozen=True)
class Country:
    """A country outline with the position of its label."""

    name: str
    rank: int
    label_lon: float
    label_lat: float
    geometry: BaseGeometry


@dataclass(frozen=True)
class Place:
    """A populated place."""

    name: str
    lon: float
    lat: float
    population: int
    capital: bool


@lru_cache(maxsize=1)
def load_countries() -> tuple[Country, ...]:
    """Natural Earth country outlines (simplified)."""
    features = json.loads((BASEMAP_DIR / "countries.geojson").read_text())["features"]
    return tuple(
        Country(
            name=f["properties"]["name"],
            rank=f["properties"]["rank"],
            label_lon=f["properties"]["lx"],
            label_lat=f["properties"]["ly"],
            geometry=shape(f["geometry"]),
        )
        for f in features
    )


@lru_cache(maxsize=1)
def load_places() -> tuple[Place, ...]:
    """Natural Earth populated places."""
    places = json.loads((BASEMAP_DIR / "places.json").read_text())
    return tuple(
        Place(p["name"], p["lon"], p["lat"], int(p["pop"]), bool(p["capital"])) for p in places
    )


def distance_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance (haversine formula)."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((phi2 - phi1) / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def compass_direction(lon1: float, lat1: float, lon2: float, lat2: float) -> str:
    """Direction from point 1 to point 2, e.g. ``"NE"``."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta = math.radians(lon2 - lon1)
    bearing = math.degrees(
        math.atan2(
            math.sin(delta) * math.cos(phi2),
            math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(delta),
        )
    )
    return COMPASS[round((bearing % 360) / 45) % 8]


def figure_locator(bounds: tuple[float, float, float, float]) -> bytes:
    """Locator map of an AOI with bounds ``(west, south, east, north)`` in degrees."""
    west, south, east, north = bounds
    lon, lat = (west + east) / 2, (south + north) / 2
    countries, places = load_countries(), load_places()
    centre = Point(lon, lat)
    home = next((c for c in countries if c.geometry.contains(centre)), None)

    figure = Figure(figsize=(13, 5.2))
    continent, region = figure.subplots(1, 2)
    _draw_panel(continent, lon, lat, CONTINENT_SPAN, home, detailed=False)
    continent.add_patch(
        Rectangle(
            (lon - REGION_SPAN[0], lat - REGION_SPAN[1]),
            2 * REGION_SPAN[0],
            2 * REGION_SPAN[1],
            fill=False,
            ec="#ffcc00",
            lw=1.2,
            zorder=4,
        )
    )
    _draw_panel(region, lon, lat, REGION_SPAN, home, detailed=True)

    where = f"{lat:.4f}N {lon:.4f}E" + (f", {home.name}" if home else "")
    figure.suptitle(f"Location: {where}  ({_nearby_text(lon, lat, places)})", fontsize=12)
    figure.tight_layout()
    return to_png(figure)


def _nearby_text(lon: float, lat: float, places: tuple[Place, ...]) -> str:
    """E.g. "12 km NE of Smallville; 85 km SW of Big City"."""
    by_distance = sorted(places, key=lambda p: distance_km(lon, lat, p.lon, p.lat))
    references = by_distance[:1]
    big = next((p for p in by_distance if p.population >= 300_000), None)
    if big is not None and big not in references:
        references.append(big)
    return "; ".join(
        f"{distance_km(p.lon, p.lat, lon, lat):.0f} km "
        f"{compass_direction(p.lon, p.lat, lon, lat)} of {p.name}"
        for p in references
    )


@dataclass
class _LabelPlacer:
    """Places text labels without overlaps, inside a view.

    Boxes are ``(x0, x1, y0, y1)`` in degrees, estimated from the number of characters.
    """

    x_range: tuple[float, float]
    char_width: float
    line_height: float
    placed: list[tuple[float, float, float, float]] = field(default_factory=list)

    def is_free(self, label_box: tuple[float, float, float, float]) -> bool:
        x0, x1, y0, y1 = label_box
        return not any(x0 < b[1] and b[0] < x1 and y0 < b[3] and b[2] < y1 for b in self.placed)

    def place_beside(self, place: Place, prefer_left: bool) -> bool | None:
        """Find room for a city label left or right of its dot.

        Returns True for left, False for right, or None if there is no room.
        """
        width = (len(place.name) + 1) * self.char_width
        for left in (prefer_left, not prefer_left):
            x0 = place.lon - width if left else place.lon
            label_box = (x0, x0 + width, place.lat, place.lat + self.line_height)
            inside = label_box[0] > self.x_range[0] if left else label_box[1] < self.x_range[1]
            if inside and self.is_free(label_box):
                self.placed.append(label_box)
                return left
        return None

    def place_centred(self, text: str, lon: float, lat: float) -> bool:
        """Place a label centred on a point if there is room."""
        half_width = len(text) * self.char_width / 2
        half_height = self.line_height / 2
        label_box = (lon - half_width, lon + half_width, lat - half_height, lat + half_height)
        if not self.is_free(label_box):
            return False
        self.placed.append(label_box)
        return True


def _draw_panel(
    axes: Axes,
    lon: float,
    lat: float,
    span: tuple[float, float],
    home: Country | None,
    detailed: bool,
) -> None:
    dx, dy = span
    x0, x1 = lon - dx, lon + dx
    y0, y1 = max(lat - dy, -85.0), min(lat + dy, 85.0)
    view = box(x0, y0, x1, y1)
    axes.set_facecolor("#0d2235")  # sea

    visible = [c for c in load_countries() if c.geometry.intersects(view)]
    _draw_outlines(
        axes, [c.geometry for c in visible], "#2b313c", "#6b7280", 0.8 if detailed else 0.5
    )
    if home is not None:
        _draw_outlines(axes, [home.geometry], "#3a4252", "#9aa0a6", 1.0)

    # Labels keep away from the frame so they are not cut off.
    label_area = (x0 + 0.2 * dx, x1 - 0.2 * dx, y0 + 0.05 * dy, y1 - 0.08 * dy)
    placer = _LabelPlacer((x0, x1), char_width=0.027 * dx, line_height=0.075 * dy)
    _draw_places(axes, placer, lon, lat, span, label_area, detailed)
    for country in sorted(visible, key=lambda c: c.rank):
        in_area = (
            label_area[0] < country.label_lon < label_area[1]
            and label_area[2] < country.label_lat < label_area[3]
        )
        wanted = detailed or country.rank <= 2
        if (
            in_area
            and wanted
            and placer.place_centred(country.name, country.label_lon, country.label_lat)
        ):
            axes.text(
                country.label_lon,
                country.label_lat,
                country.name,
                fontsize=9 if detailed else 8,
                color="#c9ccd1",
                ha="center",
                va="center",
                alpha=0.85,
                style="italic",
                clip_on=True,
            )

    axes.plot(lon, lat, marker="*", ms=14, color="#ff3b30", mec="white", mew=0.8, zorder=5)
    axes.set_xlim(x0, x1)
    axes.set_ylim(y0, y1)
    axes.set_aspect(1 / math.cos(math.radians(lat)))
    no_ticks(axes)
    width_km = 2 * dx * 111.32 * math.cos(math.radians(lat))
    axes.set_title(f"~{width_km:,.0f} km across", fontsize=10, color=MUTED)


def _draw_outlines(
    axes: Axes, geometries: list[BaseGeometry], face: str, edge: str, width: float
) -> None:
    rings = []
    for geometry in geometries:
        polygons = getattr(geometry, "geoms", [geometry])
        rings += [list(polygon.exterior.coords) for polygon in polygons]
    axes.add_collection(PolyCollection(rings, facecolors=face, edgecolors=edge, linewidths=width))


def _draw_places(
    axes: Axes,
    placer: _LabelPlacer,
    lon: float,
    lat: float,
    span: tuple[float, float],
    label_area: tuple[float, float, float, float],
    detailed: bool,
) -> None:
    """Cities: a few big ones on the continent view, more when zoomed in."""
    dx, dy = span
    x0, x1 = lon - dx, lon + dx
    in_view = [
        p
        for p in load_places()
        if x0 + 0.03 * dx < p.lon < x1 - 0.03 * dx and label_area[2] < p.lat < label_area[3]
    ]
    if detailed:
        chosen = sorted(in_view, key=lambda p: -p.population)[:16]
    else:
        chosen = [
            p
            for p in in_view
            if (p.capital and p.population >= 2_000_000) or p.population >= 8_000_000
        ]
    for place in sorted(chosen, key=lambda p: -p.population):
        near_star = lon - 0.35 * dx < place.lon < lon and abs(place.lat - lat) < 0.1 * dy
        prefer_left = place.lon > x1 - 0.4 * dx or near_star
        left = placer.place_beside(place, prefer_left)
        if left is None:
            continue
        axes.plot(place.lon, place.lat, "o", ms=4 if detailed else 3, color=TEXT, zorder=3)
        axes.text(
            place.lon,
            place.lat,
            f"{place.name} " if left else f" {place.name}",
            ha="right" if left else "left",
            va="bottom",
            fontsize=8.5 if detailed else 7.5,
            color=TEXT,
            zorder=3,
            clip_on=True,
        )
