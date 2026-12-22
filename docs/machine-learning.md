# Machine learning design notes

This document describes how models fit into pixel-patrol, the design of the contrastive SAR
encoder, and the open questions for its next development steps. For instructions on training
and using a model, see [Add a model](../README.md#add-a-model) in the README.

## Where a model fits

pixel-patrol splits every build-up analysis into two parts:

- **Change detection** turns the Sentinel-1 images of two periods into a score for every
  pixel. A model can replace this part.
- **Decision** applies the threshold, measures the noise floor, forms zones over time, checks
  the zones in optical images, and reaches a verdict. Every detector shares this part.

The interface between the two parts is the `ChangeDetector` protocol in
`src/pixel_patrol/analysis/change.py`. The README describes its members.

The noise floor calibrates every detector to the data. For each month, pixel-patrol also
uses the detector to compare the two halves of the month's passes, where nothing real
changed. The largest group of changed pixels between the halves sets the smallest area that
counts as change in that month. A detector that reacts to speckle or weather therefore raises
its own bar.

The airfield analysis doesn't use a change detector. Its object detectors, `detect_s1` and
`detect_s2` in `src/pixel_patrol/analysis/airfield.py`, are the place to add a trained object
detection model later.

## The contrastive SAR encoder

The code is in `src/pixel_patrol/ml/contrastive/`:

| File | Contents |
|---|---|
| `encoder.py` | `SarEncoder`, a fully convolutional network. Its dilated 3 x 3 convolutions give each pixel a view of 33 pixels (about 330 meters), and it outputs an embedding of unit length for each pixel. `encoder_input` converts a stack of images into the normalized median VV and VH backscatter in dB. |
| `pairs.py` | The training data. `month_pairs` builds one pair of images for each month, from the median of the odd and of the even passes of each orbit track. `PairCrops` draws random crops with the same rotation and flip for both images, and different noise and brightness offsets for each image. |
| `loss.py` | The pixel-level InfoNCE loss. Embeddings of the same pixel in both images are positive pairs; embeddings of other sampled pixels, 8 pixels apart, are negatives. |
| `checkpoint.py` | The versioned checkpoint format: architecture, weights, calibrated thresholds, and training notes. |
| `detector.py` | `ContrastiveDetector`, which embeds both periods for each orbit track and averages the cosine distance. The `classic` detector decides whether a change is an increase or a decrease. |

The training command, `pixel-patrol-train`, is in `src/pixel_patrol/ml/train.py`.

### Why the training pairs are month halves

The two halves of one month show the same objects and structures. They differ only in
speckle, weather, and moisture, which is exactly what a change detector should ignore. Images
of different places are negatives, so the embedding must describe the local structure, such as
buildings, vehicles, fields, or forest.

This choice is conservative: the model never learns to ignore a real change, because the
pairs contain none. The model also doesn't learn to ignore seasonal changes, such as crops
growing, so the `previous_year` baseline remains useful.

### How the thresholds are calibrated

After training, pixel-patrol measures the embedding distances of the held-out pairs, which
show no change:

- The `normal` threshold is the distance that 0.5% of these pixels exceed.
- The `high` threshold is the distance that 2% of these pixels exceed.

The noise floor then decides which groups of pixels above the threshold are large enough to
count.

## Training data

Every analysis caches its downloads, so the training data grows as you use pixel-patrol. To
build a dedicated training set, run analyses over representative areas and seasons: cities,
industrial and military sites, farmland, forest, and areas with snow. You can also download
data directly with `SentinelClient.fetch_s1` in `src/pixel_patrol/data/sentinel.py`.

## Open questions

The following questions are open for the next development steps:

- **Evaluation.** Comparing detectors requires examples of known changes, and of known
  non-changes such as snow, floods, and harvests. The synthetic data in `tests/synthetic.py`
  is a start. A small set of labeled examples from past reports would be better.
- **Training pairs.** Adjacent months without known change, or the same month in different
  years, would teach the model to ignore seasonal changes. They also risk teaching it to
  ignore slow real change.
- **Inputs.** The encoder only uses median VV and VH backscatter. Candidates for more inputs
  are statistics of the individual passes, such as variance or quantiles, separate ascending
  and descending orbits, and Sentinel-2 bands.
- **Architecture.** The small network runs well on a CPU. A pretrained SAR foundation model
  could replace `SarEncoder` behind the same checkpoint format.
- **Direction of change.** The `classic` detector decides whether a change is an increase or
  a decrease. A trained output layer could predict it instead.
- **Thresholds.** With labeled data, the thresholds could target a chosen false alarm rate
  per square kilometer.
