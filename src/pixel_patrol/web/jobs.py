"""In-process job queue. Analyses take minutes and openEO rate-limits per account, so jobs run
one at a time on a background thread. Job state is persisted as JSON next to the outputs so the
history survives restarts."""

from __future__ import annotations

import json
import logging
import queue
import threading
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from pixel_patrol.config import Settings
from pixel_patrol.web.runners import Runner

log = logging.getLogger(__name__)
MAX_LOG_LINES = 500


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Job:
    id: str
    aoi_name: str
    mode: str
    fn: str
    kwargs: dict
    plan: list[str]
    request: dict
    overrides: dict = field(default_factory=dict)  # merged into Settings for this job
    status: str = "queued"  # queued | running | succeeded | failed | cancelled | interrupted
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    summary: str | None = None
    report_path: str | None = None  # relative to the output dir
    log: list[str] = field(default_factory=list)

    def public(self, include_log: bool = True) -> dict:
        d = asdict(self)
        d["report_url"] = f"/outputs/{self.report_path}" if self.report_path else None
        if not include_log:
            d.pop("log")
            d.pop("request")
        return d


class _JobLogHandler(logging.Handler):
    """Routes pipeline log records to the job that is currently running."""

    def __init__(self, manager: JobManager):
        super().__init__(logging.INFO)
        self.manager = manager
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s",
                                            "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        job = self.manager.current
        if job is not None:
            with self.manager.lock:
                job.log.append(self.format(record))
                del job.log[:-MAX_LOG_LINES]


class JobManager:
    def __init__(self, settings: Settings, runner: Runner, state_dir: Path):
        self.settings, self.runner = settings, runner
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()
        self.current: Job | None = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._handler = _JobLogHandler(self)
        self._thread: threading.Thread | None = None
        self._load()

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        for name in ("pixel_patrol", "openeo"):
            lg = logging.getLogger(name)
            lg.addHandler(self._handler)
            lg.setLevel(min(lg.level or logging.INFO, logging.INFO))
        self._thread = threading.Thread(target=self._worker, name="pp-job-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=5)
        for name in ("pixel_patrol", "openeo"):
            logging.getLogger(name).removeHandler(self._handler)

    # ---------------------------------------------------------------- API
    def submit(self, job: Job) -> Job:
        with self.lock:
            self.jobs[job.id] = job
            self._save(job)
        self._queue.put(job.id)
        return job

    def new_id(self) -> str:
        return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]

    def list(self) -> list[Job]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        """Only queued jobs can be cancelled (a running openEO download can't be interrupted)."""
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or job.status != "queued":
                return False
            job.status, job.finished_at = "cancelled", _now()
            self._save(job)
            return True

    # ---------------------------------------------------------------- internals
    def _worker(self) -> None:
        while (job_id := self._queue.get()) is not None:
            job = self.jobs.get(job_id)
            if job is None or job.status != "queued":
                continue
            self._run(job)

    def _run(self, job: Job) -> None:
        with self.lock:
            job.status, job.started_at, self.current = "running", _now(), job
            self._save(job)
        try:
            out_root = Path(self.settings.output_dir).resolve()
            geojson = out_root / "_web" / "aois" / f"{job.aoi_name}.geojson"
            result = self.runner(job.fn, geojson, job.kwargs, self._job_settings(job))
            job.summary = result.get("summary")
            if result.get("report"):
                rp = Path(result["report"]).resolve()
                job.report_path = str(rp.relative_to(out_root)) if rp.is_relative_to(out_root) else None
            job.status = "succeeded"
        except Exception as e:  # surface any pipeline error to the UI
            log.exception("Job %s failed", job.id)
            job.status, job.error = "failed", f"{type(e).__name__}: {e}"
            job.log.append(traceback.format_exc())
        finally:
            with self.lock:
                job.finished_at, self.current = _now(), None
                self._save(job)

    def _job_settings(self, job: Job) -> Settings:
        s = self.settings.model_copy(deep=True)
        for key, value in job.overrides.items():
            if isinstance(value, dict):
                setattr(s, key, getattr(s, key).model_copy(update=value))
            else:
                setattr(s, key, value)
        return s

    def _save(self, job: Job) -> None:
        (self.state_dir / f"{job.id}.json").write_text(json.dumps(asdict(job), indent=1))

    def _load(self) -> None:
        for f in self.state_dir.glob("*.json"):
            try:
                job = Job(**json.loads(f.read_text()))
            except (json.JSONDecodeError, TypeError):
                continue
            if job.status in ("queued", "running"):  # server stopped mid-run
                job.status, job.error = "interrupted", "Server restarted before the job finished"
                self._save(job)
            self.jobs[job.id] = job
