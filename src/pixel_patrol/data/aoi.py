"""The area of interest (AOI): a lon/lat polygon read from GeoJSON."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

WGS84 = "EPSG:4326"
POLYGON_TYPES = ("Polygon", "MultiPolygon")


@dataclass(frozen=True)
class AOI:
    """A named polygon in WGS 84 longitude/latitude.

    Attributes:
        geometry: Polygon or MultiPolygon in EPSG:4326, as GeoJSON requires.
        name: Short name used for output and cache directories.
    """

    geometry: BaseGeometry
    name: str = "aoi"

    @property
    def openeo_extent(self) -> dict[str, float | str]:
        """The bounding box as an openEO ``spatial_extent``."""
        west, south, east, north = self.geometry.bounds
        return {"west": west, "south": south, "east": east, "north": north, "crs": WGS84}

    @property
    def geojson(self) -> dict[str, Any]:
        """The geometry as a GeoJSON mapping."""
        return dict(mapping(self.geometry))

    @property
    def utm_epsg(self) -> int:
        """EPSG code of the UTM zone that contains the AOI centroid."""
        centroid = self.geometry.centroid
        zone = int((centroid.x + 180) // 6) + 1
        return (32600 if centroid.y >= 0 else 32700) + zone

    @property
    def approx_area_km2(self) -> float:
        """Area of the bounding box in km² (a fast estimate, good enough for size limits)."""
        west, south, east, north = self.geometry.bounds
        mean_lat = math.radians((south + north) / 2)
        return (east - west) * 111.32 * math.cos(mean_lat) * (north - south) * 110.57

    def buffered(self, meters: float) -> AOI:
        """The AOI grown by ``meters``, measured in its UTM zone.

        Radar filters need about 150 m of surroundings around each pixel. Downloading a
        buffered area keeps the edge of the AOI (or all of a small AOI) usable.
        """
        utm = f"EPSG:{self.utm_epsg}"
        grown = reproject(self.geometry, WGS84, utm).buffer(meters, join_style="mitre")
        return AOI(reproject(grown, utm, WGS84), name=f"{self.name}_ctx{int(meters)}")

    def raster_mask(self, x: np.ndarray, y: np.ndarray, crs: str | None) -> np.ndarray:
        """Boolean ``(len(y), len(x))`` mask of the grid pixel centres inside the AOI."""
        geometry = self.geometry
        if crs and crs != WGS84:
            geometry = reproject(geometry, WGS84, crs)
        xx, yy = np.meshgrid(np.asarray(x), np.asarray(y))
        return shapely.contains_xy(geometry, xx, yy)


def reproject(geometry: BaseGeometry, source_crs: str, target_crs: str) -> BaseGeometry:
    """Transform a shapely geometry between coordinate reference systems."""
    transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)

    def transform(coords: np.ndarray) -> np.ndarray:
        return np.column_stack(transformer.transform(coords[:, 0], coords[:, 1]))

    return shapely.transform(geometry, transform)


def load_aoi(source: str | Path | dict[str, Any], name: str | None = None) -> AOI:
    """Read an AOI from a GeoJSON file path or an already parsed GeoJSON object.

    Accepts a FeatureCollection (all polygons are merged), a Feature, a Polygon or a
    MultiPolygon. Coordinates must be longitude/latitude (EPSG:4326).

    Args:
        source: Path to a ``.geojson`` file, or a parsed GeoJSON dict.
        name: AOI name. Defaults to the file name without extension, or ``"aoi"``.

    Raises:
        ValueError: If the GeoJSON holds no polygon or is not in lon/lat.
    """
    if isinstance(source, dict):
        data = source
        default_name = "aoi"
    else:
        path = Path(source)
        data = json.loads(path.read_text())
        default_name = path.stem

    geometry = _polygon_from_geojson(data)
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    west, south, east, north = geometry.bounds
    if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
        raise ValueError("AOI coordinates must be longitude/latitude (EPSG:4326)")
    return AOI(geometry, name=name or default_name)


def _polygon_from_geojson(data: dict[str, Any]) -> BaseGeometry:
    kind = data.get("type")
    if kind == "FeatureCollection":
        parts = [shape(f["geometry"]) for f in data.get("features", []) if f.get("geometry")]
        if not parts:
            raise ValueError("The FeatureCollection contains no geometries")
        geometry = unary_union(parts)
    elif kind == "Feature":
        geometry = shape(data["geometry"])
    elif kind in POLYGON_TYPES:
        geometry = shape(data)
    else:
        raise ValueError(f"Unsupported GeoJSON type {kind!r}: the AOI must be a polygon")
    if geometry.geom_type not in POLYGON_TYPES:
        raise ValueError(f"The AOI must be a polygon, got a {geometry.geom_type}")
    return geometry
