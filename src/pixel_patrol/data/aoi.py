"""Load and validate the area of interest (AOI) from GeoJSON."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


@dataclass
class AOI:
    geometry: BaseGeometry  # EPSG:4326 (GeoJSON spec)
    name: str = "aoi"

    @property
    def bbox(self) -> dict:
        """Bounding box in the dict form openEO's spatial_extent expects."""
        west, south, east, north = self.geometry.bounds
        return {"west": west, "south": south, "east": east, "north": north, "crs": "EPSG:4326"}

    @property
    def geojson(self) -> dict:
        return mapping(self.geometry)

    @property
    def approx_area_km2(self) -> float:
        # Rough equirectangular estimate; good enough to choose sync vs batch.
        import math

        west, south, east, north = self.geometry.bounds
        lat = math.radians((south + north) / 2)
        return (east - west) * 111.32 * math.cos(lat) * (north - south) * 110.57


def load_aoi(source: str | Path | dict) -> AOI:
    """Accept a path, a GeoJSON string, or a parsed dict (Feature, FeatureCollection, Geometry)."""
    name = "aoi"
    if isinstance(source, dict):
        data = source
    else:
        p = Path(str(source))
        if p.exists():
            data = json.loads(p.read_text())
            name = p.stem
        else:
            data = json.loads(str(source))

    gtype = data.get("type")
    if gtype == "FeatureCollection":
        geoms = [shape(f["geometry"]) for f in data["features"] if f.get("geometry")]
        if not geoms:
            raise ValueError("FeatureCollection contains no geometries")
        geom = unary_union(geoms)
    elif gtype == "Feature":
        geom = shape(data["geometry"])
    elif gtype in {"Polygon", "MultiPolygon"}:
        geom = shape(data)
    else:
        raise ValueError(f"Unsupported GeoJSON type: {gtype!r} (need Polygon/MultiPolygon)")

    if geom.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError(f"AOI must be a polygon, got {geom.geom_type}")
    if not geom.is_valid:
        geom = geom.buffer(0)
    minx, miny, maxx, maxy = geom.bounds
    if not (-180 <= minx <= maxx <= 180 and -90 <= miny <= maxy <= 90):
        raise ValueError("Coordinates must be lon/lat in EPSG:4326")
    return AOI(geometry=geom, name=name)
