"""Runners execute one job. The real one calls the pipeline; the fake one is for UI/QA testing.

A runner is any callable ``(fn_name, geojson_path, kwargs, settings) -> dict`` returning a dict
with at least ``summary`` and optionally ``report`` (path to an HTML file under the output dir).
"""

from __future__ import annotations

import html
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

from pixel_patrol.config import Settings

Runner = Callable[[str, Path, dict, Settings], dict]
log = logging.getLogger("pixel_patrol.web.runner")


def pipeline_runner(fn: str, geojson: Path, kwargs: dict, settings: Settings) -> dict:
    from pixel_patrol import pipeline

    result = getattr(pipeline, fn)(geojson, settings=settings, **kwargs)
    if not result.get("report"):  # `run` (land-cover change) writes no HTML, only a quicklook
        quicklook = Path(settings.output_dir) / geojson.stem / "quicklook.png"
        if quicklook.exists():
            result["report"] = str(quicklook)
    return result


def fake_runner(fn: str, geojson: Path, kwargs: dict, settings: Settings) -> dict:
    """No network: logs a few steps, writes a tiny report. Deterministic hooks for QA:
    an AOI name containing 'fail' raises; PIXEL_PATROL_FAKE_DELAY sets seconds per step."""
    delay = float(os.getenv("PIXEL_PATROL_FAKE_DELAY", "0.2"))
    name = geojson.stem
    for step in ("authenticating (fake)", "downloading Sentinel-1/2 (fake)", "detecting objects (fake)"):
        log.info("%s: %s", name, step)
        time.sleep(delay)
    if "fail" in name:
        raise RuntimeError("Fake failure requested (AOI name contains 'fail')")
    out = Path(settings.output_dir) / name / f"fake_{fn}"
    out.mkdir(parents=True, exist_ok=True)
    summary = f"FAKE {fn} run for {name}\n" + "\n".join(f"  {k}: {v}" for k, v in kwargs.items())
    report = out / "report.html"
    report.write_text(
        "<!doctype html><meta charset=utf-8><title>fake report</title>"
        "<style>:root{color-scheme:dark}body{background:#0f1115;color:#e6e6e6;font-family:system-ui}"
        f"</style><h1 data-testid=fake-report>Fake report</h1><pre>{html.escape(summary)}</pre>")
    return {"aoi": name, "summary": summary, "report": str(report)}


RUNNERS: dict[str, Runner] = {"pipeline": pipeline_runner, "fake": fake_runner}
