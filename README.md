# pixel-patrol

Find new structures, vehicles and aircraft in any area you draw as GeoJSON, using free
Copernicus satellite data: **Sentinel-1 radar** (works through clouds, sensitive to metal)
and **Sentinel-2 optical** imagery (to confirm what the radar sees).

```bash
pixel-patrol area.geojson --start 2021-01 --end 2022-02
```

```
GeoJSON + dates ──► download S1 + S2 via openEO (cached) ──► radar change per month
                                                               │   (change detector:
                                                               │    classic or a trained model)
                                                               ▼
                          report.html ◄── verdict ◄── zones + noise floor + optical check
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                  # the analysis
pip install -e ".[ml]"            # + learned change detectors (PyTorch)
pip install -e ".[web]"           # + the map UI
pip install -e ".[dev,ml,web]"    # everything, for development
```

The first run prints a login link for a free [Copernicus Data Space](https://dataspace.copernicus.eu)
account; the token is cached afterwards. For servers and CI, see [Credentials](#credentials).

## Usage

```
pixel-patrol GEOJSON --start DATE --end DATE [--analysis buildup|airfield]
             [--sensitivity auto|normal|high] [--model classic|CHECKPOINT]
             [--baseline ...] [--output DIR] [--credentials FILE] [--open] [-v]
```

| Argument | Meaning |
|---|---|
| `GEOJSON` | Area of interest: a Polygon, MultiPolygon, Feature or FeatureCollection in lon/lat |
| `--start`, `--end` | `YYYY-MM-DD` or `YYYY-MM` (a month means its first day for `--start`, its last for `--end`) |
| `--analysis` | `buildup` (default): month by month, did new structures or vehicles appear? `airfield`: aircraft-sized objects on hard surfaces |
| `--sensitivity` | `normal`, `high` (weaker and smaller changes, more false alarms), or `auto` (default): normal, then rescan at high if nothing is found |
| `--model` | Change detector: `classic` (default, no training needed) or a checkpoint from `pixel-patrol-train` |
| `--baseline` | buildup: `previous_month` (default), `first_month` (cumulative) or `previous_year` (seasonal); airfield: `none` (default) or `previous_year` |

Examples:

```bash
pixel-patrol site.geojson --start 2021-01 --end 2022-02 --open
pixel-patrol site.geojson --start 2021-01 --end 2022-02 --baseline previous_year
pixel-patrol site.geojson --start 2021-01 --end 2022-02 --model weights/sar_contrastive.pt
pixel-patrol airbase.geojson --start 2024-09-01 --end 2024-11-30 --analysis airfield --baseline previous_year
```

Outputs go to `outputs/<aoi>/<run>/`: `report.html` (self-contained, opens offline),
`result.json` (everything, machine-readable) and `summary.txt`. Downloads are cached in
`outputs/<aoi>/raw/` and reused by later runs, so re-running with other options is fast.

## How the analysis works

### Build-up (`--analysis buildup`)

1. **Download.** Sentinel-1 and Sentinel-2, one request per quarter, for the AOI **plus 300 m**
   of surroundings (the radar filters need context; only change inside the AOI is reported).
2. **Radar change per month.** Each month's passes are compared with the baseline by a
   *change detector* (see [Machine learning](#machine-learning)). The classic detector takes
   the per-pixel median backscatter (VV, VH) on matching orbit tracks, removes the overall
   shift (snow, soil moisture) and patterns larger than about 300 m, and flags compact changes
   above 4 dB (3 dB at high sensitivity).
3. **Noise floor.** Each month's passes are split into odd and even halves. Nothing real
   changes between them, so the largest "change" the detector finds there is what speckle and
   weather alone produce. Only larger clusters count.
4. **Zones.** Significant areas of all months are merged into numbered zones and followed
   through time: first seen, strongest, last seen, still there at the end.
5. **Optical check.** In the clearest Sentinel-2 scene of an active month, the zone's fine
   texture (rows of vehicles, containers) is compared with a ring around it, and with the same
   ratio before the zone became active, so snow, season and lighting cancel out.
6. **Verdict.** A build-up is at least 2 consecutive months that are at least 2.5× the normal
   month, add at least twice as much as disappeared, and reach at least 2 ha (capped at 10% of
   the AOI for small areas). Month to month, a single such month also counts if the new area
   does not disappear again. A result found only by the high-sensitivity rescan is labelled
   **LOW-CONFIDENCE**.

### Airfield (`--analysis airfield`)

1. **Hard surfaces:** low vegetation (Sentinel-2) and dark radar return (Sentinel-1), limited
   to the main airfield, with plane-sized holes filled.
2. **Objects per date:** compact blobs far brighter than that day's apron in radar (metal
   airframes are strong reflectors), or unlike both the apron and the pixel's usual look in
   optical images (so runway paint is ignored).
3. **Parking positions:** detections are grouped into spots with an occupancy (share of
   dates with an object): `long-term` or `intermittent`.

Limits: at 10 m per pixel this shows where something large and metallic appeared or is
parked. It cannot count single vehicles or identify aircraft types.

## Machine learning

The analyses depend only on a small interface, `ChangeDetector`
(`src/pixel_patrol/analysis/change.py`): given the radar passes of two periods, return
per-pixel scores for more and less radar return. Thresholds, noise floor, zones, optical
check and verdict work the same for any detector.

`src/pixel_patrol/ml/` holds the learned detector and its training code. It is a SAR encoder
trained with **contrastive learning**: two halves of one month's passes (same place, only
speckle and weather differ) must map to the same per-pixel embedding. The change score
between two periods is the embedding distance.

```bash
pixel-patrol-train --data outputs --output weights/sar_contrastive.pt -v   # uses cached downloads
pixel-patrol site.geojson --start 2021-01 --end 2022-02 --model weights/sar_contrastive.pt
```

Design notes and next steps are in [docs/machine-learning.md](docs/machine-learning.md).

## Web UI

```bash
pip install -e ".[web]"
pixel-patrol-web --open          # http://127.0.0.1:8000
pixel-patrol-web --fake          # no openEO: placeholder reports, for UI work and tests
```

Draw or upload an area, pick dates, and run the build-up or airfield analysis. Jobs run one at
a time in the background; the Runs and Reports tabs show logs and reports. See
`src/pixel_patrol/web/` (FastAPI backend, plain ES modules, vendored Leaflet).

## Credentials

- Interactive (default): follow the login link printed on the first run.
- Non-interactive: `--credentials FILE` with lines `client id: ...` and `client secret: ...`,
  or the environment variables `OPENEO_CLIENT_ID`, `OPENEO_CLIENT_SECRET`,
  `OPENEO_CREDENTIALS_FILE` (see `.env.example`).

## Project layout

| Path | Contents |
|---|---|
| `src/pixel_patrol/cli.py` | The `pixel-patrol` command |
| `src/pixel_patrol/pipeline.py` | One run: requests, downloads, analysis, report |
| `src/pixel_patrol/settings.py` | openEO connection and credentials |
| `src/pixel_patrol/data/` | AOI, time windows, Sentinel downloads with cache, `ImageStack` |
| `src/pixel_patrol/analysis/` | Change detection interface, radar and optical helpers, build-up, verdict, airfield |
| `src/pixel_patrol/ml/` | Contrastive SAR encoder, training data, loss, checkpoints, `pixel-patrol-train` |
| `src/pixel_patrol/report/` | Figures, locator map and the HTML reports |
| `src/pixel_patrol/web/` | Web UI and JSON API (`pixel-patrol-web`) |
| `tests/` | Unit tests on synthetic data, end-to-end pipeline tests, web and browser tests |
| `docs/` | Design notes |

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). In short:

```bash
pip install -e ".[dev,ml,web]" && pre-commit install
ruff check src tests && ruff format --check src tests && mypy   # PEP 8, PEP 257, PEP 484
pytest                                                          # unit, pipeline and API tests
pytest -m e2e                                                   # browser tests (needs the e2e extra)
```
