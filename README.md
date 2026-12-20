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
| `src/pixel_patrol/models/tessera.py` | Tessera foundation-model adapter (stub to fill in) |
| `src/pixel_patrol/models/custom.py` | Loads your TorchScript segmentation model, runs tiled inference |
| `src/pixel_patrol/analysis/change.py` | Class areas, transitions, change mask, new objects |
| `src/pixel_patrol/analysis/summary.py` | Human-readable report |
| `src/pixel_patrol/pipeline.py` | End-to-end orchestration |
| `src/pixel_patrol/cli.py` | `pixel-patrol` CLI |
| `configs/default.yaml` | Settings (env vars override, e.g. `OPENEO_CLIENT_ID`) |

## Plugging in a model

Subclass `ChangeModel`, implement `segment(image (C,H,W), bands) -> SegmentationResult`, and
optionally return `embeddings` so that `change_map` can score change using embedding distance
(this is how Tessera embeddings are meant to be used). Register the model in `models/__init__.py`.

## Credentials

Interactive use: `pixel-patrol login` (device flow; the token is cached by the openEO client).
Headless use: set `OPENEO_CLIENT_ID` / `OPENEO_CLIENT_SECRET` (see `.env.example`).
