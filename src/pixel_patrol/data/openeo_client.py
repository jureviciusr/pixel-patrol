"""Sentinel-2 retrieval through openEO (default: Copernicus Data Space Ecosystem)."""

from __future__ import annotations

import logging
from pathlib import Path

import openeo
import xarray as xr

from pixel_patrol.config import S2_SCL, OpenEOConfig
from pixel_patrol.data.aoi import AOI
from pixel_patrol.data.timeline import TimeWindow

log = logging.getLogger(__name__)

# SCL classes to mask: 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow
_SCL_BAD = [0, 1, 3, 8, 9, 10, 11]
SYNC_MAX_KM2 = 100.0


class Sentinel2Client:
    def __init__(self, cfg: OpenEOConfig):
        self.cfg = cfg
        self._conn: openeo.Connection | None = None

    # ---------- auth ----------
    @property
    def connection(self) -> openeo.Connection:
        if self._conn is None:
            conn = openeo.connect(self.cfg.backend_url)
            if self.cfg.auth_method == "client_credentials":
                conn.authenticate_oidc_client_credentials(
                    client_id=self.cfg.client_id,
                    client_secret=self.cfg.client_secret,
                    provider_id=self.cfg.provider_id,
                )
            else:
                # Device-code flow on first use; refresh token is cached afterwards.
                conn.authenticate_oidc(provider_id=self.cfg.provider_id)
            self._conn = conn
        return self._conn

    # ---------- process graphs ----------
    def build_cube(self, aoi: AOI, window: TimeWindow, bands: list[str]) -> openeo.DataCube:
        """Load all requested bands, cloud-mask with SCL, clip to the AOI polygon."""
        cube = self.connection.load_collection(
            self.cfg.collection,
            spatial_extent=aoi.bbox,
            temporal_extent=window.extent,
            bands=[*bands, S2_SCL],
            max_cloud_cover=self.cfg.max_cloud_cover,
        )
        scl = cube.band(S2_SCL)
        bad = scl == _SCL_BAD[0]
        for v in _SCL_BAD[1:]:
            bad = bad | (scl == v)
        cube = cube.filter_bands(bands).mask(bad)
        # 20/60 m bands are resampled by the backend onto the 10 m grid of the first band.
        return cube.mask_polygon(aoi.geojson)

    def build_composite(self, aoi: AOI, window: TimeWindow, bands: list[str]) -> openeo.DataCube:
        """Cloud-free median composite for one window (single time step)."""
        return self.build_cube(aoi, window, bands).reduce_dimension(dimension="t", reducer="median")

    # ---------- execution ----------
    def _run(self, cube: openeo.DataCube, out: Path, aoi: AOI, title: str) -> Path:
        out.parent.mkdir(parents=True, exist_ok=True)
        mode = self.cfg.mode
        if mode == "sync" and aoi.approx_area_km2 > SYNC_MAX_KM2:
            log.info("AOI ~%.0f km² > %s km², switching to batch", aoi.approx_area_km2, SYNC_MAX_KM2)
            mode = "batch"
        if mode == "sync":
            cube.download(out, format="netCDF")
        else:
            job = cube.create_job(title=title, out_format="netCDF")
            job.start_and_wait()
            job.get_results().download_file(out)
        return out

    def fetch_time_series(self, aoi: AOI, window: TimeWindow, bands: list[str], out_dir: Path) -> xr.Dataset:
        """All cloud-masked acquisitions in the window: dims (t, y, x), one var per band."""
        path = out_dir / f"{aoi.name}_{window.start}_{window.end}_ts.nc"
        if not path.exists():
            self._run(self.build_cube(aoi, window, bands), path, aoi, f"pixel-patrol ts {aoi.name}")
        return xr.open_dataset(path)

    def fetch_composite(self, aoi: AOI, window: TimeWindow, bands: list[str], out_dir: Path) -> xr.Dataset:
        path = out_dir / f"{aoi.name}_{window.start}_{window.end}_median.nc"
        if not path.exists():
            self._run(self.build_composite(aoi, window, bands), path, aoi, f"pixel-patrol {aoi.name}")
        return xr.open_dataset(path)

    def fetch_before_after(
        self, aoi: AOI, window: TimeWindow, bands: list[str], out_dir: Path
    ) -> tuple[xr.Dataset, xr.Dataset, tuple[TimeWindow, TimeWindow]]:
        before_w, after_w = window.split()
        before = self.fetch_composite(aoi, before_w, bands, out_dir)
        after = self.fetch_composite(aoi, after_w, bands, out_dir)
        return before, after, (before_w, after_w)
