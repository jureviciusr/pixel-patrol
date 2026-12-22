"""Job runners: the real one calls the pipeline, the fake one is for UI work and tests.

A runner is any callable ``(analysis, geojson_path, options, settings) -> RunOutcome``.
"""

from __future__ import annotations

import html
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pixel_patrol.data.aoi import load_aoi
from pixel_patrol.pipeline import run
from pixel_patrol.settings import Settings
from pixel_patrol.web.schemas import to_pipeline_request

log = logging.getLogger("pixel_patrol.web.runner")


@dataclass(frozen=True)
class RunOutcome:
    """What a finished job reports back.

    Attributes:
        summary: Plain-text summary shown in the UI.
        report: Path of the HTML report, if one was written.
    """

    summary: str
    report: Path | None = None


Runner = Callable[[str, Path, dict[str, Any], Settings], RunOutcome]


def pipeline_runner(
    analysis: str, geojson: Path, options: dict[str, Any], settings: Settings
) -> RunOutcome:
    """Run the real analysis (downloads from openEO)."""
    request = to_pipeline_request(analysis, options, load_aoi(geojson))
    result = run(request, settings)
    return RunOutcome(result.summary, result.report)


def fake_runner(
    analysis: str, geojson: Path, options: dict[str, Any], settings: Settings
) -> RunOutcome:
    """Pretend to run: log a few steps and write a tiny report, without network access.

    Hooks for tests: an AOI name containing ``fail`` raises an error, and the environment
    variable ``PIXEL_PATROL_FAKE_DELAY`` sets the seconds per step (default 0.2).
    """
    delay = float(os.getenv("PIXEL_PATROL_FAKE_DELAY", "0.2"))
    name = geojson.stem
    for step in ("authenticating", "downloading Sentinel-1/2", "analysing"):
        log.info("%s: %s (fake)", name, step)
        time.sleep(delay)
    if "fail" in name:
        raise RuntimeError("Fake failure requested (AOI name contains 'fail')")

    out_dir = Path(settings.output_dir) / name / f"fake_{analysis}"
    out_dir.mkdir(parents=True, exist_ok=True)
    details = "\n".join(f"  {key}: {value}" for key, value in options.items())
    summary = f"FAKE {analysis} run for {name}\n{details}"
    report = out_dir / "report.html"
    report.write_text(
        "<!doctype html><meta charset=utf-8><title>fake report</title>"
        "<style>:root{color-scheme:dark}body{background:#0f1115;color:#e6e6e6;"
        "font-family:system-ui}</style><h1 data-testid=fake-report>Fake report</h1>"
        f"<pre>{html.escape(summary)}</pre>"
    )
    return RunOutcome(summary, report)


RUNNERS: dict[str, Runner] = {"pipeline": pipeline_runner, "fake": fake_runner}
