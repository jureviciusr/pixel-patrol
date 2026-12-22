"""In-memory representation of a downloaded Sentinel-2 time series."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import xarray as xr

from pixel_patrol.data.timeline import TimeWindow


@dataclass
class ImageStack:
    data: np.ndarray        # (T, H, W, C) float32 reflectance DN, NaN where masked
    dates: list[date]       # (T,)
    bands: list[str]        # (C,)
    x: np.ndarray           # (W,) pixel-centre coords in `crs`
    y: np.ndarray           # (H,)
    crs: str | None         # e.g. "EPSG:32634"

    # ---------- construction ----------
    @classmethod
    def from_dataset(cls, ds: xr.Dataset, bands: list[str]) -> ImageStack:
        missing = [b for b in bands if b not in ds]
        if missing:
            raise ValueError(f"Bands {missing} not in downloaded data ({list(ds.data_vars)})")
        da = xr.concat([ds[b] for b in bands], dim="band").transpose("t", "y", "x", "band")
        data = da.values.astype(np.float32)
        # Backends may encode nodata as 0 instead of NaN after masking.
        data[data <= 0] = np.nan
        dates = [np.datetime64(t, "D").astype(object) for t in ds["t"].values]
        return cls(data, dates, list(bands), ds["x"].values, ds["y"].values, _crs_of(ds))

    @classmethod
    def concat(cls, stacks: list[ImageStack]) -> ImageStack:
        """Join stacks of the same grid along time (sorted, duplicate dates dropped)."""
        stacks = [s for s in stacks if len(s.dates)]
        ref = stacks[0]
        stacks = [s.align_to(ref) for s in stacks]
        data = np.concatenate([s.data for s in stacks])
        dates = [d for s in stacks for d in s.dates]
        order, seen = [], set()
        for i in sorted(range(len(dates)), key=lambda i: dates[i]):
            if dates[i] not in seen:
                seen.add(dates[i])
                order.append(i)
        return cls(data[order], [dates[i] for i in order], ref.bands, ref.x, ref.y, ref.crs)

    # ---------- views ----------
    @property
    def valid(self) -> np.ndarray:
        """(T, H, W) bool: clear observation (all bands present)."""
        return np.isfinite(self.data).all(-1)

    @property
    def doys(self) -> np.ndarray:
        return np.array([min(d.timetuple().tm_yday, 365) for d in self.dates], dtype=np.int32)

    @property
    def pixel_area_ha(self) -> float:
        dx = abs(float(self.x[1] - self.x[0])) if len(self.x) > 1 else 10.0
        dy = abs(float(self.y[1] - self.y[0])) if len(self.y) > 1 else 10.0
        if self.crs == "EPSG:4326":  # degrees -> rough metres
            dx, dy = dx * 111_320 * np.cos(np.radians(self.y.mean())), dy * 110_570
        return dx * dy / 10_000

    def subset(self, window: TimeWindow) -> ImageStack:
        idx = [i for i, d in enumerate(self.dates) if window.contains(d)]
        return ImageStack(self.data[idx], [self.dates[i] for i in idx], self.bands,
                          self.x, self.y, self.crs)

    def drop_empty(self, min_valid_fraction: float = 0.01) -> ImageStack:
        """Remove acquisitions that are (almost) fully clouded over the AOI."""
        v = self.valid.reshape(len(self.dates), -1).mean(1)
        idx = np.where(v >= min_valid_fraction)[0]
        return ImageStack(self.data[idx], [self.dates[i] for i in idx], self.bands,
                          self.x, self.y, self.crs)

    def composite(self) -> np.ndarray:
        """Cloud-free median composite as (C, H, W)."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels
            return np.moveaxis(np.nanmedian(self.data, axis=0), -1, 0)

    def align_to(self, other: ImageStack) -> ImageStack:
        """Nearest-neighbour regrid onto `other`'s grid (separate downloads may differ by a px)."""
        if self.data.shape[1:3] == other.data.shape[1:3] and np.allclose(self.x, other.x) \
                and np.allclose(self.y, other.y):
            return self
        xi = np.abs(self.x[None, :] - other.x[:, None]).argmin(1)
        yi = np.abs(self.y[None, :] - other.y[:, None]).argmin(1)
        return ImageStack(self.data[:, yi][:, :, xi], self.dates, self.bands,
                          other.x, other.y, other.crs)

    # ---------- georeferencing ----------
    def pixel_to_lonlat(self, row: float, col: float) -> tuple[float, float]:
        xs = float(np.interp(col, np.arange(len(self.x)), self.x))
        ys = float(np.interp(row, np.arange(len(self.y)), self.y))
        if not self.crs or self.crs == "EPSG:4326":
            return xs, ys
        from pyproj import Transformer

        lon, lat = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True).transform(xs, ys)
        return float(lon), float(lat)


def _crs_of(ds: xr.Dataset) -> str | None:
    for name in ("crs", "spatial_ref"):
        if name in ds.variables:
            attrs = ds[name].attrs
            for key in ("crs_wkt", "spatial_ref"):
                if key in attrs:
                    try:
                        from pyproj import CRS
                        from pyproj.exceptions import CRSError

                        epsg = CRS.from_wkt(attrs[key]).to_epsg()
                        return f"EPSG:{epsg}" if epsg else None
                    except (CRSError, ValueError):
                        return None
            if "epsg_code" in attrs:
                return f"EPSG:{attrs['epsg_code']}"
    return None
