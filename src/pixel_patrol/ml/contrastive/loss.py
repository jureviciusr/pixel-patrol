"""Pixel-level InfoNCE loss for dense embeddings."""

from __future__ import annotations

import torch
from torch import nn


def sample_pixels(
    first: torch.Tensor, second: torch.Tensor, spacing_px: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Embeddings of both views at the same pixels of a jittered grid.

    Neighbouring pixels have nearly identical embeddings and would be confusing negatives,
    so pixels are taken at least about ``spacing_px`` apart.

    Args:
        first: ``(B, D, H, W)`` embeddings of the first views.
        second: ``(B, D, H, W)`` embeddings of the second views, same places.
        spacing_px: Grid spacing.
        generator: Random generator for the jitter.

    Returns:
        Two ``(N, D)`` tensors whose rows correspond.
    """
    _, dim, height, width = first.shape
    rows = torch.arange(spacing_px // 2, height, spacing_px)
    cols = torch.arange(spacing_px // 2, width, spacing_px)
    jitter = spacing_px // 4
    grid_rows, grid_cols = torch.meshgrid(rows, cols, indexing="ij")
    grid_rows = grid_rows.flatten() + _jitter(grid_rows.numel(), jitter, generator)
    grid_cols = grid_cols.flatten() + _jitter(grid_cols.numel(), jitter, generator)
    grid_rows = grid_rows.clamp(0, height - 1).to(first.device)
    grid_cols = grid_cols.clamp(0, width - 1).to(first.device)

    def gather(embeddings: torch.Tensor) -> torch.Tensor:
        picked = embeddings[:, :, grid_rows, grid_cols]  # (B, D, N per image)
        return picked.permute(0, 2, 1).reshape(-1, dim)

    return gather(first), gather(second)


def _jitter(count: int, size: int, generator: torch.Generator) -> torch.Tensor:
    if size == 0:
        return torch.zeros(count, dtype=torch.long)
    return torch.randint(-size, size + 1, (count,), generator=generator)


def info_nce(anchors: torch.Tensor, positives: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric InfoNCE: each anchor must be most similar to its own positive.

    Args:
        anchors: ``(N, D)`` unit-length embeddings.
        positives: ``(N, D)`` unit-length embeddings; row ``i`` is the positive of anchor
            ``i`` and every other row is a negative.
        temperature: Softmax temperature; lower values punish hard negatives more.
    """
    logits = anchors @ positives.T / temperature
    targets = torch.arange(len(anchors), device=anchors.device)
    loss_a = nn.functional.cross_entropy(logits, targets)
    loss_b = nn.functional.cross_entropy(logits.T, targets)
    return (loss_a + loss_b) / 2
