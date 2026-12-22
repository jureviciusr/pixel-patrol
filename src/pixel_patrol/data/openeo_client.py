"""Sentinel-2 retrieval through openEO (default: Copernicus Data Space Ecosystem)."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import openeo
import xarray as xr
from openeo.rest import OpenEoApiPlainError

from pixel_patrol.config import S2_SCL, OpenEOConfig
from pixel_patrol.data.aoi import AOI
from pixel_patrol.data.timeline import TimeWindow

log = logging.getLogger(__name__)

# SCL classes to mask: 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow
_SCL_BAD = [0, 1, 3, 8, 9, 10, 11]
SYNC_MAX_KM2 = 100.0


class Sentinel2Client:
    """Thread-safe: one authenticated connection shared by parallel requests."""

    def __init__(self, cfg: OpenEOConfig, max_retries: int = 6):
        self.cfg = cfg
        self.max_retries = max_retries
        self._conn: openeo.Connection | None = None
        self._lock = threading.Lock()

    # ---------- auth ----------
    @property
    def connection(self) -> openeo.Connection:
        with self._lock:
            return self._connect()

    def _connect(self) -> openeo.Connection:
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
                conn.authenticate_oidc(provider_id=self.cfg.provider_id, display=_show_login)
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
        bad_classes = [c for c in _SCL_BAD if not (c == 11 and not self.cfg.mask_snow)]
        bad = scl == bad_classes[0]
        for v in bad_classes[1:]:
            bad = bad | (scl == v)
        cube = cube.filter_bands(bands).mask(bad)
        # 20/60 m bands are resampled by the backend onto the 10 m grid of the first band.
        return cube.mask_polygon(aoi.geojson)

    def build_composite(self, aoi: AOI, window: TimeWindow, bands: list[str]) -> openeo.DataCube:
        """Cloud-free median composite for one window (single time step)."""
        return self.build_cube(aoi, window, bands).reduce_dimension(dimension="t", reducer="median")

    # ---------- execution ----------
    def _run(self, build, out: Path, aoi: AOI, title: str) -> Path:
        """build: callable returning the DataCube (re-run on retry: it also hits the API)."""
        out.parent.mkdir(parents=True, exist_ok=True)
        mode = self.cfg.mode
        if mode == "sync" and aoi.approx_area_km2 > SYNC_MAX_KM2:
            log.info("AOI ~%.0f km² > %s km², switching to batch", aoi.approx_area_km2, SYNC_MAX_KM2)
            mode = "batch"
        for attempt in range(self.max_retries + 1):
            try:
                cube = build()
                if mode == "sync":
                    cube.download(out, format="netCDF")
                else:
                    job = cube.create_job(title=title, out_format="netCDF")
                    job.start_and_wait()
                    job.get_results().download_file(out)
                return out
            except OpenEoApiPlainError as e:  # e.g. 429 Too Many Requests / 503
                if e.http_status_code not in (429, 502, 503, 504) or attempt == self.max_retries:
                    raise
                wait = 5 * 2 ** attempt
                log.warning("openEO %s, retrying in %ss (%s)", e.http_status_code, wait, title)
                time.sleep(wait)
        return out

    def fetch_time_series(self, aoi: AOI, window: TimeWindow, bands: list[str], out_dir: Path) -> xr.Dataset:
        """All cloud-masked S2 acquisitions in the window: dims (t, y, x), one var per band."""
        tag = _tag(bands) + ("" if self.cfg.max_cloud_cover == 30 else f"c{int(self.cfg.max_cloud_cover)}") \
            + ("" if self.cfg.mask_snow else "snow")
        prefix = f"{aoi.name}_s2_{tag}"
        if (hit := _covering(out_dir, prefix, window)) is not None:
            return hit
        path = out_dir / f"{prefix}_{window.start}_{window.end}.nc"
        return self._cached(path, lambda: self.build_cube(aoi, window, bands), aoi)

    def fetch_composite(self, aoi: AOI, window: TimeWindow, bands: list[str], out_dir: Path) -> xr.Dataset:
        path = out_dir / f"{aoi.name}_s2median_{_tag(bands)}_{window.start}_{window.end}.nc"
        return self._cached(path, lambda: self.build_composite(aoi, window, bands), aoi)

    # ---------- Sentinel-1 ----------
    def build_s1_cube(self, aoi: AOI, window: TimeWindow) -> openeo.DataCube:
        """Sentinel-1 GRD, terrain-corrected sigma0 (linear), VV+VH, on the AOI's UTM 10 m grid.

        Radar is cloud-independent and metal objects (aircraft, vehicles, hangars) are strong
        corner reflectors, while smooth concrete aprons are dark: ideal for spotting parked aircraft.
        """
        cube = self.connection.load_collection(
            "SENTINEL1_GRD",
            spatial_extent=aoi.bbox,
            temporal_extent=window.extent,
            bands=["VV", "VH"],
        )
        cube = cube.sar_backscatter(coefficient="sigma0-ellipsoid")
        cube = cube.resample_spatial(resolution=10, projection=aoi.utm_epsg)
        return cube.mask_polygon(aoi.geojson)

    def fetch_s1_time_series(self, aoi: AOI, window: TimeWindow, out_dir: Path) -> xr.Dataset:
        prefix = f"{aoi.name}_s1"
        if (hit := _covering(out_dir, prefix, window)) is not None:
            return hit
        path = out_dir / f"{prefix}_{window.start}_{window.end}.nc"
        return self._cached(path, lambda: self.build_s1_cube(aoi, window), aoi)

    # ---------- cache ----------
    def _cached(self, path: Path, build, aoi: AOI) -> xr.Dataset:
        if path.exists() and path.stat().st_size == 0:
            log.warning("Discarding empty cache file %s", path.name)
            path.unlink()
        if not path.exists():
            tmp = path.with_suffix(".part")
            log.info("Requesting %s", path.name)
            self._run(build, tmp, aoi, f"pixel-patrol {path.stem}")
            if not tmp.exists() or tmp.stat().st_size == 0:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"openEO returned an empty file for {path.name}")
            tmp.rename(path)  # only complete downloads land in the cache
        return xr.open_dataset(path)


def _show_login(text: str = "", **_kw) -> None:
    """Device-flow login instructions. openEO print()s them by default, which is lost when
    running as a server (stdout buffered / not visible); log them so they reach the web UI job log.
    The progress spinner lines (no URL) are skipped."""
    if "http" in text:
        log.warning("openEO login required: %s", text.strip())


def _tag(bands: list[str]) -> str:
    import hashlib

    return hashlib.sha1(",".join(bands).encode()).hexdigest()[:6]


def _covering(out_dir: Path, prefix: str, window: TimeWindow) -> xr.Dataset | None:
    """Reuse an already-downloaded file whose period contains `window` (trimmed in time)."""
    from datetime import date

    for f in sorted(Path(out_dir).glob(f"{prefix}_*.nc")):
        try:
            a, b = (date.fromisoformat(x) for x in f.stem[len(prefix) + 1:].split("_"))
        except ValueError:
            continue
        if f.stat().st_size == 0:
            continue
        if a <= window.start and b >= window.end and (a, b) != (window.start, window.end):
            log.info("Reusing %s for %s..%s", f.name, window.start, window.end)
            ds = xr.open_dataset(f)
            return ds.sel(t=slice(str(window.start), str(window.end)))
    return None
