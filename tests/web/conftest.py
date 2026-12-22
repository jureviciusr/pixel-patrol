"""Shared fixtures for the web UI tests: an app wired to the fake runner and a temp output dir."""

from __future__ import annotations

import time

import pytest

from pixel_patrol.settings import Settings

pytest.importorskip("fastapi")

# ~2 x 2 km square near Vilnius
SQUARE = {
    "type": "Feature",
    "properties": {},
    "geometry": {
        "type": "Polygon",
        "coordinates": [
            [[25.25, 54.67], [25.28, 54.67], [25.28, 54.69], [25.25, 54.69], [25.25, 54.67]]
        ],
    },
}


@pytest.fixture
def settings(tmp_path):
    return Settings(output_dir=tmp_path / "outputs")


@pytest.fixture
def client(settings, monkeypatch):
    from fastapi.testclient import TestClient

    from pixel_patrol.web.app import create_app

    monkeypatch.setenv("PIXEL_PATROL_FAKE_DELAY", "0")
    with TestClient(create_app(settings, runner="fake")) as c:
        yield c


def wait_for(client, job_id, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise TimeoutError(job)
