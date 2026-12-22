from dataclasses import replace
from datetime import date

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pixel_patrol.analysis import buildup, radar  # noqa: E402
from pixel_patrol.analysis.change import load_detector  # noqa: E402
from pixel_patrol.data.timeline import month_windows  # noqa: E402
from pixel_patrol.ml.contrastive import (  # noqa: E402
    ContrastiveDetector,
    EncoderConfig,
    SarEncoder,
    encoder_input,
    load_checkpoint,
    save_checkpoint,
)
from pixel_patrol.ml.contrastive.checkpoint import Checkpoint  # noqa: E402
from pixel_patrol.ml.contrastive.loss import info_nce, sample_pixels  # noqa: E402
from pixel_patrol.ml.contrastive.pairs import PairCrops, month_pairs  # noqa: E402
from pixel_patrol.ml.train import (  # noqa: E402
    TrainingConfig,
    calibrate_thresholds,
    split_for_calibration,
    train_encoder,
)
from tests.synthetic import every, radar_stack, step  # noqa: E402

SMALL = EncoderConfig(width=8, embedding_dim=8, dilations=(1, 2))
QUICK = TrainingConfig(epochs=2, batch_size=4, crop_px=32, crops_per_epoch=8, device="cpu")


def six_months(seed=0, effects=None):
    return radar_stack(every(3, date(2021, 1, 1), 60), (48, 48), effects, seed=seed)


def test_encoder_output_shape_and_unit_length():
    encoder = SarEncoder(SMALL)
    embeddings = encoder.embed(encoder_input(six_months()))
    assert embeddings.shape == (8, 48, 48)
    assert np.allclose(np.linalg.norm(embeddings, axis=0), 1.0, atol=1e-4)
    assert SMALL.receptive_field_px == 9


def test_info_nce_prefers_matching_pairs():
    anchors = torch.nn.functional.normalize(torch.randn(16, 8), dim=1)
    noise = torch.nn.functional.normalize(torch.randn(16, 8), dim=1)
    assert info_nce(anchors, anchors, 0.1) < info_nce(anchors, noise, 0.1)


def test_sample_pixels_keeps_correspondence():
    first = torch.randn(2, 8, 32, 32)
    a, b = sample_pixels(first, first.clone(), 8, torch.Generator().manual_seed(0))
    assert a.shape == (2 * 16, 8) and torch.equal(a, b)


def test_month_pairs_and_crops():
    pairs = month_pairs(six_months(), "synthetic")
    assert len(pairs) == 6 and pairs[0].first.shape == (2, 48, 48)
    first, second = PairCrops(pairs, crop_px=32, crops_per_epoch=3)[0]
    assert first.shape == second.shape == (2, 32, 32)
    assert not torch.equal(first, second)  # independent noise per view


def test_training_calibration_and_checkpoint_round_trip(tmp_path):
    pairs = month_pairs(six_months(), "synthetic")
    training, calibration = split_for_calibration(pairs, 0.2, seed=0)
    encoder, history = train_encoder(training, QUICK, SMALL)
    assert len(history) == 2 and all(np.isfinite(history))
    thresholds = calibrate_thresholds(encoder, calibration)
    assert 0 <= thresholds["high"] <= thresholds["normal"] <= 2

    path = tmp_path / "model.pt"
    save_checkpoint(Checkpoint(encoder, thresholds, {"note": "test"}), path)
    loaded = load_checkpoint(path)
    assert loaded.thresholds == thresholds and loaded.training == {"note": "test"}
    image = encoder_input(six_months())
    assert np.allclose(loaded.encoder.embed(image), encoder.embed(image), atol=1e-5)

    detector = load_detector(str(path))
    assert isinstance(detector, ContrastiveDetector) and detector.name == "model-model"


def test_contrastive_detector_drives_the_buildup_analysis():
    """An untrained encoder still gives a well-formed change map the analysis can use."""
    detector = ContrastiveDetector(SarEncoder(SMALL), {"normal": 0.5, "high": 0.3})
    effects = [(step(date(2021, 3, 1), 9.0), slice(18, 30), slice(18, 30))]
    s1 = six_months(effects=effects)
    months = month_windows(date(2021, 1, 1), date(2021, 6, 30))
    first, second = s1.subset(months[1]), s1.subset(months[2])
    valid = radar.footprint([first, second], detector.border_px)
    change = detector.compare(first, second, valid)
    assert change.increase.shape == (48, 48)
    assert (change.increase >= 0).all() and (change.decrease >= 0).all()
    assert not change.increase[~valid].any()
    assert change.increase[20:28, 20:28].mean() > change.increase[valid].mean()

    result = buildup.analyse(s1, None, months, detector, buildup.BuildupParams())
    assert result.detector == "contrastive" and len(result.month_changes) == 6


def test_wrong_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "other.pt"
    torch.save({"format": "something-else"}, path)
    with pytest.raises(ValueError, match="not a"):
        load_checkpoint(path)
    assert replace(QUICK, device="auto").torch_device in ("cpu", "cuda")
