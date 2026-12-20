"""End-to-end: GeoJSON + lookback -> Sentinel-2 via openEO -> segmentation -> change summary."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pixel_patrol.analysis.change import compare, dataset_to_array
from pixel_patrol.analysis.summary import summarize
from pixel_patrol.config import Settings
from pixel_patrol.data.aoi import load_aoi
from pixel_patrol.data.openeo_client import Sentinel2Client
from pixel_patrol.data.timeline import parse_lookback
from pixel_patrol.models import get_model

log = logging.getLogger(__name__)


def run(geojson: str | Path | dict, lookback: str, settings: Settings | None = None) -> dict:
    settings = settings or Settings.load()
    aoi = load_aoi(geojson)
    window = parse_lookback(lookback)
    model = get_model(settings.model)

    bands = settings.bands
    if model.required_bands:
        missing = set(model.required_bands) - set(bands)
        if missing:
            raise ValueError(f"Model needs bands {sorted(missing)} not in settings.bands")

    out_dir = Path(settings.output_dir) / aoi.name
    raw_dir = out_dir / "raw"
    log.info("AOI %s (~%.1f km²), window %s..%s", aoi.name, aoi.approx_area_km2, window.start, window.end)

    client = Sentinel2Client(settings.openeo)
    ds_before, ds_after, (w_before, w_after) = client.fetch_before_after(aoi, window, bands, raw_dir)

    img_before = dataset_to_array(ds_before, bands)
    img_after = dataset_to_array(ds_after, bands)
    seg_before = model.segment(img_before, bands)
    seg_after = model.segment(img_after, bands)

    report, changed = compare(model, seg_before, seg_after)
    text = summarize(report, w_before, w_after)

    np.save(out_dir / "mask_before.npy", seg_before.mask)
    np.save(out_dir / "mask_after.npy", seg_after.mask)
    np.save(out_dir / "changed.npy", changed)
    result = {"aoi": aoi.name, "window": [str(window.start), str(window.end)],
              "report": asdict(report), "summary": text}
    (out_dir / "report.json").write_text(json.dumps(result, indent=2, default=str))
    (out_dir / "summary.txt").write_text(text)
    return result
