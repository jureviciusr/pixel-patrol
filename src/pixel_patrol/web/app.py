"""FastAPI app: serves the map UI, a small JSON API and the generated reports.

    pixel-patrol serve                    # real pipeline
    pixel-patrol serve --fake             # no openEO, instant fake reports (UI development / QA)
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pixel_patrol import __version__
from pixel_patrol.config import Settings
from pixel_patrol.data.aoi import load_aoi
from pixel_patrol.web import schemas
from pixel_patrol.web.jobs import Job, JobManager
from pixel_patrol.web.runners import RUNNERS, Runner

STATIC = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None, runner: Runner | str = "pipeline",
               max_area_km2: float = schemas.MAX_AREA_KM2, auth_label: str | None = None) -> FastAPI:
    settings = settings or Settings.load()
    settings.output_dir = Path(settings.output_dir).resolve()
    out_root: Path = settings.output_dir
    runner_name = runner if isinstance(runner, str) else getattr(runner, "__name__", "custom")
    run_fn = RUNNERS[runner] if isinstance(runner, str) else runner
    aoi_dir = out_root / "_web" / "aois"
    aoi_dir.mkdir(parents=True, exist_ok=True)
    jobs = JobManager(settings, run_fn, out_root / "_web" / "jobs")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        jobs.start()
        yield
        jobs.stop()

    app = FastAPI(title="pixel-patrol", version=__version__, lifespan=lifespan)
    app.state.jobs = jobs

    def _prepare(req: schemas.JobRequest) -> dict:
        """Validate AOI + dates and translate to a pipeline call. 422 on any problem."""
        try:
            aoi = load_aoi(req.aoi)
            area = aoi.approx_area_km2
            if area > max_area_km2:
                raise ValueError(f"Area is {area:.1f} km²; the limit is {max_area_km2:.0f} km². "
                                 "Draw a smaller area.")
            if area < schemas.MIN_AREA_KM2:
                raise ValueError(f"Area is too small ({area * 100:.2f} ha)")
            fn, kwargs = schemas.pipeline_call(req.params)
            plan = schemas.describe(req.params)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        w, s, e_, n = aoi.geometry.bounds
        return {"aoi": {"name": schemas.aoi_name(req, aoi.geometry), "area_km2": round(area, 2),
                        "bbox": [w, s, e_, n]},
                "fn": fn, "kwargs": kwargs, "overrides": schemas.settings_overrides(req.params),
                "plan": plan, "geometry": aoi.geojson}

    # ------------------------------------------------------------------ API
    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "runner": runner_name}

    @app.get("/api/meta")
    def meta():
        return {"version": __version__, "runner": runner_name, "today": str(date.today()),
                "auth": auth_label,
                "min_date": str(schemas.MIN_DATE), "max_area_km2": max_area_km2,
                "modes": [
                    {"id": "buildup", "label": "Build-up check",
                     "help": "Month by month: where do new radar-bright structures/vehicles appear? "
                             "Compare month after month, with the first month, or with a year earlier."},
                    {"id": "patrol", "label": "Object patrol",
                     "help": "Aircraft/vehicle-sized objects on hard surfaces, optional reference period."},
                    {"id": "compare", "label": "Compare periods",
                     "help": "Radar + optical comparison of 2–6 periods (months, years, ranges)."},
                    {"id": "analyze", "label": "Land-cover change",
                     "help": "Segmentation-based land-cover change over a window."},
                ]}

    @app.post("/api/plan")
    def plan(req: schemas.JobRequest):
        p = _prepare(req)
        p.pop("geometry")
        return p

    @app.post("/api/jobs", status_code=201)
    def submit(req: schemas.JobRequest):
        p = _prepare(req)
        name = p["aoi"]["name"]
        (aoi_dir / f"{name}.geojson").write_text(json.dumps(
            {"type": "Feature", "properties": {"name": name}, "geometry": p["geometry"]}))
        job = Job(id=jobs.new_id(), aoi_name=name, mode=req.params.mode, fn=p["fn"],
                  kwargs=p["kwargs"], overrides=p["overrides"], plan=p["plan"],
                  request=req.model_dump(mode="json"))
        return jobs.submit(job).public()

    @app.get("/api/jobs")
    def list_jobs():
        return [j.public(include_log=False) for j in jobs.list()]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        if (job := jobs.get(job_id)) is None:
            raise HTTPException(404, "No such job")
        return job.public()

    @app.delete("/api/jobs/{job_id}")
    def cancel_job(job_id: str):
        if jobs.get(job_id) is None:
            raise HTTPException(404, "No such job")
        if not jobs.cancel(job_id):
            raise HTTPException(409, "Only queued jobs can be cancelled")
        return jobs.get(job_id).public()

    @app.get("/api/reports")
    def reports():
        """Every report.html under the output dir, including CLI runs."""
        files = sorted(out_root.glob("*/*/report.html"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [{"aoi": p.parent.parent.name, "run": p.parent.name,
                 "url": f"/outputs/{p.relative_to(out_root)}",
                 "modified": date.fromtimestamp(p.stat().st_mtime).isoformat()} for p in files]

    # ------------------------------------------------------------------ static
    app.mount("/outputs", StaticFiles(directory=out_root), name="outputs")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app
