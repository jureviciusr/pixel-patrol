"""HTTP API with the fake runner (no network)."""

import json

from pixel_patrol.web.app import create_app

from .conftest import SQUARE, wait_for

BUILDUP = {"mode": "buildup", "from_month": "2021-01", "to_month": "2021-06"}


def test_health_and_meta(client):
    assert client.get("/api/health").json()["status"] == "ok"
    meta = client.get("/api/meta").json()
    assert meta["runner"] == "fake"
    assert {m["id"] for m in meta["modes"]} == {"buildup", "patrol", "compare", "analyze"}


def test_index_and_static(client):
    r = client.get("/")
    assert r.status_code == 200 and 'data-testid="map"' in r.text
    for path in ("/static/app.css", "/static/js/main.js", "/static/vendor/leaflet/leaflet.js",
                 "/static/vendor/leaflet-draw/leaflet.draw.js"):
        assert client.get(path).status_code == 200, path


def test_plan(client):
    r = client.post("/api/plan", json={"aoi": SQUARE, "name": "test", "params": BUILDUP})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["fn"] == "buildup" and body["aoi"]["name"].startswith("test_")
    assert 3 < body["aoi"]["area_km2"] < 5
    assert "geometry" not in body


def test_plan_rejects_bad_aoi_and_dates(client):
    point = {"type": "Point", "coordinates": [25, 54]}
    assert client.post("/api/plan", json={"aoi": point, "params": BUILDUP}).status_code == 422
    bad = {**BUILDUP, "to_month": "2020-01"}
    r = client.post("/api/plan", json={"aoi": SQUARE, "params": bad})
    assert r.status_code == 422 and "after" in json.dumps(r.json())


def test_area_limit(settings):
    from fastapi.testclient import TestClient

    with TestClient(create_app(settings, runner="fake", max_area_km2=1.0)) as c:
        r = c.post("/api/plan", json={"aoi": SQUARE, "params": BUILDUP})
    assert r.status_code == 422 and "limit" in r.json()["detail"]


def test_job_lifecycle(client, settings):
    r = client.post("/api/jobs", json={"aoi": SQUARE, "name": "base", "params": BUILDUP})
    assert r.status_code == 201, r.text
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "succeeded", job
    assert job["report_url"].startswith("/outputs/base_")
    assert any("fake" in line for line in job["log"])
    assert "FAKE buildup" in job["summary"]
    assert client.get(job["report_url"]).status_code == 200
    # AOI was saved for the pipeline / re-runs
    assert (settings.output_dir / "_web" / "aois" / f"{job['aoi_name']}.geojson").exists()
    listed = client.get("/api/jobs").json()
    assert [j["id"] for j in listed] == [job["id"]] and "log" not in listed[0]
    assert client.get("/api/reports").json()[0]["url"] == job["report_url"]


def test_job_failure_is_reported(client):
    r = client.post("/api/jobs", json={"aoi": SQUARE, "name": "please-fail", "params": BUILDUP})
    job = wait_for(client, r.json()["id"])
    assert job["status"] == "failed" and "Fake failure" in job["error"]


def test_cancel_and_404(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.delete("/api/jobs/nope").status_code == 404
    r = client.post("/api/jobs", json={"aoi": SQUARE, "params": BUILDUP})
    wait_for(client, r.json()["id"])
    assert client.delete(f"/api/jobs/{r.json()['id']}").status_code == 409


def test_jobs_persist_across_restart(settings, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("PIXEL_PATROL_FAKE_DELAY", "0")
    with TestClient(create_app(settings, runner="fake")) as c:
        jid = c.post("/api/jobs", json={"aoi": SQUARE, "params": BUILDUP}).json()["id"]
        wait_for(c, jid)
    with TestClient(create_app(settings, runner="fake")) as c:
        assert c.get(f"/api/jobs/{jid}").json()["status"] == "succeeded"


def test_custom_runner_receives_pipeline_call(settings):
    from fastapi.testclient import TestClient

    calls = []

    def runner(fn, geojson, kwargs, s):
        calls.append((fn, geojson.name, kwargs))
        return {"summary": "ok"}

    with TestClient(create_app(settings, runner=runner)) as c:
        params = {"mode": "patrol", "period": {"start": "2024-01-01", "end": "2024-03-31"},
                  "reference": {"kind": "year", "year": 2021}, "use_s1": False}
        jid = c.post("/api/jobs", json={"aoi": SQUARE, "name": "x", "params": params}).json()["id"]
        assert wait_for(c, jid)["status"] == "succeeded"
    assert calls == [("patrol", calls[0][1], {"since": "2024-01-01..2024-03-31", "reference": "2021",
                                              "use_s1": False})]
    assert calls[0][1].startswith("x_") and calls[0][1].endswith(".geojson")


def test_analyze_options_reach_settings(settings):
    from fastapi.testclient import TestClient

    seen = {}

    def runner(fn, geojson, kwargs, s):
        seen.update(fn=fn, comparison=s.comparison, model=s.model.name)
        return {"summary": "ok"}

    with TestClient(create_app(settings, runner=runner)) as c:
        params = {"mode": "analyze", "period": {"start": "2024-01-01", "end": "2024-06-30"},
                  "comparison": "year_over_year", "model": "tessera"}
        jid = c.post("/api/jobs", json={"aoi": SQUARE, "params": params}).json()["id"]
        assert wait_for(c, jid)["status"] == "succeeded"
    assert seen == {"fn": "run", "comparison": "year_over_year", "model": "tessera"}
    assert settings.model.name == "baseline"  # server-wide settings untouched
