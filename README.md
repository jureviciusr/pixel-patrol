# pixel-patrol

Change detection for any area you draw as GeoJSON. pixel-patrol downloads Sentinel-2 L2A imagery
through openEO, segments it and detects objects, then tells you what changed over a lookback period.

```
GeoJSON ──► AOI ──┐
                  ├─► openEO (SENTINEL2_L2A, all bands, SCL cloud mask, clip)
"last month" ─► TimeWindow ─► before / after median composites
                                     │
                         ChangeModel.segment()  (baseline | Tessera | your model)
                                     │
                         compare() ─► ChangeReport ─► summary.txt / report.json
```

## Airfield monitoring (`patrol`)

```bash
pixel-patrol patrol aoi.geojson --credentials ~/openeo.cred --reference 2021 --open
pixel-patrol view outputs          # local web page listing every report
```

- `--since` (default `last 3 months`) sets the monitored period. The report also breaks activity
  down into the last 1, 2 and 3 months, computed from the same download.
- `--reference 2021` compares with the same calendar period in 2021. It also accepts `1y` or a date range.
- Data is downloaded in parallel (S2 L2A plus S1 GRD sigma0, both now and for the reference period)
  over one shared openEO login, retrying on `429 Too Many Requests`. Files are cached in
  `outputs/<aoi>/raw/`, and a cached file that covers a requested period is reused.
- Output: `outputs/<aoi>/patrol_<period>[_vs_<year>]/report.html`, a self-contained page with a summary,
  an object map, activity over time, the latest acquisitions with boxed detections, then vs now, and a
  table of parking positions. `result.json` holds everything in machine-readable form.

How objects are found (`analysis/objects.py`):
1. **Hard-surface mask:** low NDVI (S2) and dark radar return (S1, since smooth concrete reflects radar
   away from the sensor), limited to the main airfield. Plane-sized holes are filled, and bays along the
   apron edges are included.
2. **Sentinel-1 (main sensor):** on each pass, compact blobs 10 dB or more above that day's apron level.
   Metal airframes are strong corner reflectors, and radar works through clouds.
3. **Sentinel-2:** blobs that differ from the apron *and* from the pixel's own median over time,
   so runway paint is ignored. Needs at least 5 clear dates.
4. **Parking positions:** detections are grouped into positions, each with an occupancy (share of dates
   with an object). `long-term` means most dates; `intermittent` means arrivals and departures.

Limits: at 10 m/px this detects "something aircraft-sized and metallic is here", not the type.
How strongly an aircraft returns radar depends on the orbit track (4 tracks, 6-day cycle), so
counts are noisy from pass to pass; use the 6-day mean. Fixed metal structures on the airfield
(e.g. at runway ends) show up as `long-term`.

## Web UI (`serve`)

```bash
pip install -e ".[web]"
pixel-patrol login                      # once, so the server has a cached openEO token
pixel-patrol serve --open               # http://127.0.0.1:8000
pixel-patrol serve --fake -o /tmp/pp    # no openEO: instant placeholder reports (UI work / QA)
```

A dark-mode map page:
1. **Area:** draw a rectangle or polygon (both editable after drawing), upload a GeoJSON file, or jump
   to coordinates. Basemaps: dark, dark streets, satellite.
2. **Analysis:** build-up check, object patrol, compare periods, land-cover change.
3. **Dates:** depend on the analysis. You get presets (last 3/6/12 months, same month over the last 3 years, ...)
   plus month/date pickers. A patrol can be compared with the same period N years earlier, with a given year,
   or with a custom range.
4. **Run:** the server checks the request and shows the plan (resolved windows, area, cache name) before
   anything is downloaded.

Jobs run one at a time in the background, because openEO rate-limits per account. The **Runs** tab polls
status, shows the live log and summary, and links to the HTML report. **Edit & re-run** loads a past
request back into the form. The **Reports** tab lists every `report.html` in the output dir, including
ones from CLI runs. Job history is kept in `outputs/_web/jobs/`. AOIs are saved as
`outputs/_web/aois/<name>_<hash>.geojson`; the geometry hash stops a redrawn area from reusing another
area's cached downloads.

| Path | Purpose |
|---|---|
| `src/pixel_patrol/web/app.py` | FastAPI app (`create_app(settings, runner)`): API, static UI, `/outputs` reports |
| `src/pixel_patrol/web/schemas.py` | Structured requests (dates, months, years) → pipeline calls; all validation |
| `src/pixel_patrol/web/jobs.py` | Background queue, per-job log capture, JSON persistence |
| `src/pixel_patrol/web/runners.py` | `pipeline` runner (real) and `fake` runner (QA) |
| `src/pixel_patrol/web/static/` | Plain ES modules, no build step; Leaflet + Leaflet.draw are vendored (works offline) |

API: `GET /api/meta`, `POST /api/plan` (validate only), `POST /api/jobs`, `GET /api/jobs[/{id}]`,
`DELETE /api/jobs/{id}` (cancels a queued job), `GET /api/reports`. Interactive docs are at `/docs`.

### QA / automated testing

```bash
pip install -e ".[dev,web,e2e]" && python -m playwright install chromium
pytest                        # unit + API tests (+ JS unit tests if node is installed)
pytest -m e2e                 # browser tests: draw shapes, validation, run, report, failure, re-run
pytest -m e2e --headed --slowmo 300   # watch them
```

The UI is built to be tested:
- Every control has a `data-testid`.
- `<body data-ready="true">` is set once the app has started, and `data-plan-state` (`no-aoi|pending|ok|error`)
  tracks validation.
- `window.pixelPatrol` exposes `setAoi(geojson)`, `getRequest()`, `setMode()`, `showTab()`, `jobs()` and the
  Leaflet `map`, so tests don't have to simulate drawing.

The browser tests use the **fake runner**: no openEO, a configurable delay (`PIXEL_PATROL_FAKE_DELAY`), and
a failure on demand when the AOI name contains `fail`. They also block map tiles, so they run offline.
`create_app(runner=callable)` accepts any runner, which lets tests check exactly which pipeline call a form
produces. CI (`.github/workflows/ci.yml`) runs lint, unit and browser tests, and uploads Playwright traces
when something fails.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ml]"
pixel-patrol login                                   # one-time openEO (CDSE) OIDC login
pixel-patrol analyze examples/aoi.geojson --since "last year" -v
```

Lookback options: `last week`, `last month`, `last quarter`, `last year`, `10d`, `6w`, `3m`, `2y`,
or an explicit range `2024-01-01..2024-12-31`.

Other commands:
- `pixel-patrol fetch aoi.geojson --since 6m`: download the full cloud-masked time series (for training data).
- `pixel-patrol analyze ... --model custom --weights model.pt`: run with your own model.

## Layout

| Path | Purpose |
|---|---|
| `src/pixel_patrol/data/aoi.py` | Parse and validate GeoJSON (Feature, FeatureCollection, Polygon) into a bbox and geometry |
| `src/pixel_patrol/data/timeline.py` | Turn a lookback string into a `TimeWindow` and split it into before/after windows |
| `src/pixel_patrol/data/openeo_client.py` | openEO auth, `load_collection`, SCL cloud masking, polygon clip, median composite, sync/batch download |
| `src/pixel_patrol/models/base.py` | `ChangeModel` interface plus `SegmentationResult` and `Detection` |
| `src/pixel_patrol/models/baseline.py` | Training-free NDVI/NDWI/NDBI classifier, so the pipeline runs today |
| `src/pixel_patrol/models/tessera.py` | TESSERA v2 adapter: per-pixel embeddings, k-means segments, cosine change |
| `src/pixel_patrol/models/_tessera_v2/` | Vendored TESSERA v2 student inference code (MIT) |
| `src/pixel_patrol/data/stack.py` | netCDF to `ImageStack` (T,H,W,C): subsetting, composites, grid alignment, lon/lat |
| `src/pixel_patrol/analysis/objects.py` | Aircraft-sized object detection (S1 + S2), parking positions, period comparison |
| `src/pixel_patrol/report.py` | Figures and the self-contained HTML report |
| `src/pixel_patrol/models/custom.py` | Loads your TorchScript segmentation model, runs tiled inference |
| `src/pixel_patrol/analysis/change.py` | Class areas, transitions, change mask, new objects |
| `src/pixel_patrol/analysis/summary.py` | Human-readable report |
| `src/pixel_patrol/pipeline.py` | End-to-end orchestration |
| `src/pixel_patrol/cli.py` | `pixel-patrol` CLI |
| `src/pixel_patrol/web/` | Web UI and API (`pixel-patrol serve`), see above |
| `configs/default.yaml` | Settings (env vars override, e.g. `OPENEO_CLIENT_ID`) |

## Plugging in a model

Subclass `ChangeModel`, implement `segment(image (C,H,W), bands) -> SegmentationResult`, and
optionally return `embeddings` so that `change_map` can score change using embedding distance
(this is how Tessera embeddings are meant to be used). Register the model in `models/__init__.py`.

## TESSERA

`--model tessera` (or `configs/tessera.yaml`) downloads the weights from Hugging Face
(`geotessera/TESSERA-V-2.0-2B-M`) or uses `model.weights`. It runs on CPU: about 12 min per
year of data for 16 km² on 8 threads; embeddings are cached. It describes the whole time series of
each pixel, so it suits lasting land-use change, not short-lived objects such as parked aircraft.

## Credentials

Interactive use: `pixel-patrol login` (device flow; the token is cached by the openEO client).
Headless use: `--credentials file` (lines `client id: ...` / `client secret: ...`), or
`OPENEO_CLIENT_ID` / `OPENEO_CLIENT_SECRET` / `OPENEO_CREDENTIALS_FILE` (see `.env.example`).

## Site comparison (`compare`)

For sites that are not airfields (garrisons, depots, ports):

```bash
pixel-patrol compare aoi.geojson -p 2020-02 -p 2021-02 -p 2022-02 --credentials ~/openeo.cred --open
```

- **Radar:** each period gets a median per pixel (VV, VH). Between consecutive periods (and first vs last), the app removes the overall shift from snow or soil moisture and any pattern larger than about 300 m. It then reports compact areas that changed by more than 4 dB.
- **Noise floor:** each period's passes are split into odd and even halves. Nothing real changes between those halves, so the largest "change" found there sets the significance threshold. A 150 m border is excluded.
- **Optical:** the clearest Sentinel-2 scene per period, ignoring the scene-cloud filter and keeping snow.

## Build-up check (`buildup`)

```bash
pixel-patrol buildup aoi.geojson --from 2021-01 --to 2022-02 --credentials ~/openeo.cred --open
```

This checks month by month whether new metal or structures are appearing, and whether optical images confirm it.
- `--baseline` picks what each month is compared with, using the per-pixel median radar return (VV/VH):
  - `previous_month` (default): month after month. `--from` is the baseline, then Jan→Feb, Feb→Mar, and so on.
    Each bar shows what changed during that month. Abrupt arrivals stand out, but slow change of less than 4 dB per month does not.
  - `first_month`: each month vs. `--from`, i.e. cumulative change. Use this for slow build-ups and to see whether something stays.
  - `previous_year`: each month vs. the same month a year earlier. Snow, crops and soil moisture largely cancel.
- The overall shift and patterns larger than about 300 m are removed. Compact increases of more than 4 dB that are larger than the month's noise floor count as new radar-bright area.
- Imagery is downloaded for the AOI **plus 300 m** of surroundings, because the filters need context. Without it the
  150 m edge of the polygon (or all of a small AOI) can't be analysed. Only change inside the AOI is counted. The cache
  files are named `<aoi>_ctx300_*`.
- All significant areas are merged into numbered **zones**, which are followed month by month (first seen, peak, last seen, still there at the end).
- **Optical check:** in the clearest Sentinel-2 scene of the month (snow kept), the zone's fine-grained texture is measured relative to a ring around it. It's then compared with the same ratio in scenes from the 12 months before the zone became active. Rows of vehicles or containers increase texture; snow, season and lighting cancel out.
- **Fallback (on by default, `--no-fallback` to disable):** if the normal scan finds nothing, the area is rescanned
  with high sensitivity: 3 dB instead of 4 dB, clusters of 0.1 ha or more instead of 0.3 ha, and noise floor measured
  within 100 m of the AOI instead of across the whole download. With the `previous_month` baseline it then also runs a
  cumulative scan against the first month, since slow change never crosses the monthly threshold. A fallback result is
  labelled **LOW-CONFIDENCE** (amber in the report), and the report lists which scans ran. Change maps are cached
  between scans, so the fallback costs little extra time.
- **Verdict:** build-up means at least 2 consecutive months that are at least 2.5× the normal background month, have at least twice as much new as removed area, and reach at least 2 ha (capped at 10% of the AOI for small areas). With `previous_month`, a single such month also counts if the added area isn't removed again later.
- Downloads are one request per quarter (radar and optical), in parallel and cached. Yelnya, 2020 to Q1 2022, took about 10 minutes the first time and runs in about 1.5 minutes from cache.
