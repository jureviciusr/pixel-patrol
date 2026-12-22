"""TESSERA v2 foundation model adapter (https://github.com/ucam-eo/tessera).

TESSERA turns each pixel's Sentinel-2 *time series* into a 128-d embedding that
summarises its spectral-temporal behaviour (phenology, built surfaces, water, ...).

How we use it for change detection:
  1. Encode the "before" and "after" stacks separately -> two (H, W, 128) maps.
  2. Change score = cosine distance between the two embeddings of each pixel.
  3. Segmentation (no labels yet) = k-means fitted jointly on both periods, so the
     cluster ids mean the same thing in both. Each cluster gets a readable name from
     the dominant spectral class of its pixels (water / vegetation / built_up / ...).

Replace step 3 with a trained head (`head_weights`) once you have labels:
a 1x1 linear/MLP layer on the embeddings is usually enough.

Since embeddings describe seasonal behaviour, compare seasonally aligned periods
(preferred_comparison = "year_over_year"). Sentinel-1 is not used yet; the
model accepts S2-only input, though S1 would improve robustness under cloud.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import numpy as np

from pixel_patrol.data.stack import ImageStack
from pixel_patrol.models.base import ChangeModel, SegmentationResult
from pixel_patrol.models.baseline import SpectralIndexModel

log = logging.getLogger(__name__)

# Channel order the checkpoints were trained with. This is NOT wavelength order.
TESSERA_S2_BANDS = ["B04", "B02", "B03", "B08", "B8A", "B05", "B06", "B07", "B11", "B12"]
_HF_REPOS = {"nano": "N", "small": "S", "medium": "M", "large": "L"}


def download_weights(variant: str = "medium") -> Path:
    from huggingface_hub import hf_hub_download

    repo = f"geotessera/TESSERA-V-2.0-2B-{_HF_REPOS[variant]}"
    return Path(hf_hub_download(repo, f"ckpt/student_{variant}.pt"))


class TesseraModel(ChangeModel):
    required_bands = TESSERA_S2_BANDS
    preferred_comparison = "year_over_year"
    change_threshold = 0.15   # cosine distance mapped to [0,1]; tune per use case

    def __init__(self, weights: Path | None = None, device: str = "cpu", variant: str = "medium",
                 n_clusters: int = 8, dim: int = 128, batch_pixels: int = 4096,
                 threads: int | None = None, change_threshold: float | None = None,
                 cache_dir: Path | None = None, head_weights: Path | None = None, seed: int = 0):
        import torch

        from pixel_patrol.models._tessera_v2 import infer as t_infer
        from pixel_patrol.models._tessera_v2 import model as t_model

        if threads:
            torch.set_num_threads(threads)
        self.torch, self._infer = torch, t_infer
        self.device = torch.device(device)
        self.variant, self.dim, self.batch_pixels = variant, dim, batch_pixels
        self.n_clusters, self.seed = n_clusters, seed
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if change_threshold is not None:
            self.change_threshold = change_threshold
        if head_weights is not None:
            raise NotImplementedError("Supervised head: train on embeddings, then load here")

        path = Path(weights) if weights else download_weights(variant)
        log.info("Loading TESSERA v2 %s from %s", variant, path)
        self.net = t_model.load_model(str(path), self.device)
        self._labeler = SpectralIndexModel()

    # ---------- embeddings ----------
    def encode(self, stack: ImageStack) -> np.ndarray:
        """(T, H, W, C) stack -> (H, W, dim) embeddings; zeros where no clear observation."""
        stack = stack.drop_empty()
        order = [stack.bands.index(b) for b in TESSERA_S2_BANDS]
        data = stack.data[..., order]
        valid = stack.valid
        _, h, w, _ = data.shape

        cache = None
        if self.cache_dir:
            key = hashlib.sha1(f"{self.variant}{stack.dates}{data.shape}".encode()).hexdigest()[:12]
            cache = self.cache_dir / f"tessera_{self.variant}_{stack.dates[0]}_{stack.dates[-1]}_{key}.npy"
            if cache.exists():
                return np.load(cache)

        has_obs = valid.any(0)
        log.info("Encoding %d px x %d dates on %s", int(has_obs.sum()), len(stack.dates), self.device)
        t0 = time.time()
        pix = data.transpose(1, 2, 0, 3).reshape(h * w, -1, 10)[has_obs.ravel()]
        msk = valid.transpose(1, 2, 0).reshape(h * w, -1)[has_obs.ravel()]
        doys = np.broadcast_to(stack.doys[None], msk.shape).copy()
        emb = self._infer.encode_pixels(
            self.net, np.nan_to_num(pix, nan=0.0), doys, s2_masks=msk.astype(np.uint8),
            batch_pixels=self.batch_pixels, device=self.device)
        out = np.zeros((h * w, self.net.repr_dim), np.float32)
        out[has_obs.ravel()] = emb
        out = out.reshape(h, w, -1)[..., : self.dim]
        log.info("Encoded in %.0fs", time.time() - t0)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, out)
        return out

    # ---------- segmentation ----------
    def segment(self, image: np.ndarray, bands: list[str]) -> SegmentationResult:
        raise NotImplementedError("TESSERA needs a time series; use segment_pair()")

    def segment_pair(self, before: ImageStack, after: ImageStack):
        from sklearn.cluster import MiniBatchKMeans

        eb, ea = self.encode(before), self.encode(after)
        ok_b, ok_a = np.abs(eb).sum(-1) > 0, np.abs(ea).sum(-1) > 0

        rng = np.random.default_rng(self.seed)
        pool = np.concatenate([eb[ok_b], ea[ok_a]])
        sample = pool[rng.choice(len(pool), min(len(pool), 50_000), replace=False)]
        km = MiniBatchKMeans(self.n_clusters, random_state=self.seed, n_init=3).fit(sample)

        def assign(e, ok):
            m = np.zeros(ok.shape, np.int16)  # 0 = unknown
            m[ok] = km.predict(e[ok]) + 1
            return m

        mb, ma = assign(eb, ok_b), assign(ea, ok_a)
        classes = ["unknown", *self._name_clusters(
            [mb, ma], [before.composite(), after.composite()], before.bands)]
        return (SegmentationResult(mb, classes, embeddings=eb),
                SegmentationResult(ma, classes, embeddings=ea))

    def _name_clusters(self, masks, composites, bands) -> list[str]:
        """Label each cluster by the majority rule-based spectral class of its pixels."""
        votes = np.zeros((self.n_clusters, len(self._labeler.classes)), np.int64)
        for m, comp in zip(masks, composites):
            spec = self._labeler.segment(comp, bands).mask
            for k in range(self.n_clusters):
                sel = m == k + 1
                if sel.any():
                    votes[k] += np.bincount(spec[sel], minlength=votes.shape[1])
        names, seen = [], {}
        for k in range(self.n_clusters):
            base = self._labeler.classes[int(votes[k, 1:].argmax()) + 1] if votes[k].any() else "empty"
            seen[base] = seen.get(base, 0) + 1
            names.append(f"{base}_{seen[base]}")
        return names
