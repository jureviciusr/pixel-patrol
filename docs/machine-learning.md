# Machine learning in pixel-patrol

## Where a model plugs in

The analyses are split into two parts:

1. **Change detection** (replaceable): turn the Sentinel-1 passes of two periods into
   per-pixel change scores.
2. **Decision** (shared): threshold the scores, measure the noise floor, form zones over time,
   check them in optical images and reach a verdict.

The interface between them is `ChangeDetector` in `src/pixel_patrol/analysis/change.py`:

```python
class ChangeDetector(Protocol):
    name: str          # used in run directory names, e.g. "classic"
    unit: str          # unit of the scores, for reports, e.g. "dB"
    border_px: int     # pixels at the edge where results are unreliable

    def threshold(self, sensitivity: Literal["normal", "high"]) -> float: ...
    def compare(self, before: ImageStack, after: ImageStack, valid: np.ndarray) -> ChangeMap: ...
```

`ChangeMap` holds `increase` and `decrease` scores (H x W, units of the detector) plus the dB
change of VV and VH, which reports and zone activity use whatever the detector.

The **noise floor** makes any detector calibrate itself to the data. For every month, the
detector also compares the odd with the even passes of that month, where nothing real changed.
The largest cluster it finds there sets the smallest cluster that counts in that month. A
detector that reacts to speckle or weather therefore raises its own bar.

Detectors available now:

| `--model` | Class | Scores |
|---|---|---|
| `classic` | `RadarDifferenceDetector` | Track-matched median dB difference, large-scale effects removed; threshold 4 dB (3 dB high) |
| a checkpoint path | `ContrastiveDetector` (`ml/contrastive/detector.py`) | Cosine distance of encoder embeddings; thresholds calibrated during training |

The airfield analysis does not use a change detector. Its per-date object detectors
(`detect_s1`, `detect_s2` in `analysis/airfield.py`) are the place for a trained object model
later.

## The contrastive SAR encoder (`src/pixel_patrol/ml/contrastive/`)

| File | Contents |
|---|---|
| `encoder.py` | `SarEncoder`: fully convolutional, dilated 3x3 convolutions (receptive field 33 px ≈ 330 m), unit-length per-pixel embeddings. `encoder_input` turns a stack into normalised median VV/VH dB |
| `pairs.py` | Training data: `month_pairs` makes one positive pair per month (median of odd and of even passes per track); `PairCrops` draws random crops with shared flips/rotations and independent noise and offsets |
| `loss.py` | Pixel-level InfoNCE: embeddings at the same pixel of both views are positives, other sampled pixels (8 px apart) are negatives |
| `checkpoint.py` | Versioned checkpoint: architecture, weights, calibrated thresholds, training notes |
| `detector.py` | `ContrastiveDetector`: per-track embeddings of both periods, mean cosine distance; direction (more/less) from the classic dB change |
| `../train.py` | `pixel-patrol-train`: finds cached `*_s1_*.nc`, trains, calibrates thresholds on held-out pairs (99.5% / 98% quantile of no-change distances), saves |

Why these positives: the two halves of one month show the same objects and structures and
differ only in speckle, weather and moisture. That is exactly what a change detector should
ignore. Different places are negatives, which forces the embedding to describe local
structure (buildings, vehicles, fields, forest).

## Training data

Every analysis run caches its downloads, so the training set grows with use:

```bash
pixel-patrol-train --data outputs --output weights/sar_contrastive.pt --epochs 20 -v
```

To build a dedicated training set, run analyses over representative areas and seasons (urban,
industrial, military, agricultural, forest, snow), or download them directly with
`SentinelClient.fetch_s1`.

## Open questions for the next step

- **Evaluation.** We need labelled examples of known changes (and of known non-changes such as
  snow, flooding, harvest) to compare detectors. Synthetic insertions (`tests/synthetic.py`)
  are a start; a small hand-labelled set from past reports would be better.
- **Positives.** Month halves are the conservative choice. Adjacent months without known
  change, or seasonal pairs, would teach invariance to phenology, at the risk of also
  learning to ignore slow real change.
- **Inputs.** Only VV/VH medians for now. Candidates: per-pass statistics (variance,
  quantiles), ascending/descending separately, a Sentinel-2 branch.
- **Architecture.** The small CNN runs fine on a CPU. A pretrained backbone (e.g. a SAR
  foundation model) could replace `SarEncoder` behind the same checkpoint format.
- **Direction.** The detector takes "more" or "less" from the classic dB change. A learned
  head could predict it.
- **Calibration.** Thresholds come from quantiles of no-change distances. With labels they
  could be chosen for a target false-alarm rate per km².
