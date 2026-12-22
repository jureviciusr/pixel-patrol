"""Learned change detectors and their training code (needs the ``ml`` extra: PyTorch).

The analyses only depend on the :class:`~pixel_patrol.analysis.change.ChangeDetector`
interface: give it the Sentinel-1 passes of two periods, get back a
:class:`~pixel_patrol.analysis.change.ChangeMap`. Everything learned lives here:

* :mod:`.contrastive`: a SAR encoder trained with contrastive learning. Two halves of one
  month's passes (same place, nothing really changed, different speckle and weather) must
  give the same per-pixel embedding; other places must give different ones. The change
  score between two periods is then the distance between their embeddings.
* :mod:`.train`: ``pixel-patrol-train``, which trains the encoder on cached Sentinel-1
  downloads and writes a checkpoint that ``pixel-patrol --model <checkpoint>`` loads.
"""
