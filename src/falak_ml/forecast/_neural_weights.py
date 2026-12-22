# SPDX-License-Identifier: SUL-1.0
"""Weights targets across overlapping training windows and held-out dates."""

from __future__ import annotations

import numpy as np
import torch


def _relative(weights: np.ndarray, split: str) -> np.ndarray:
    """Scales before summing, separately for training and validation."""
    maximum = weights.max()
    if maximum == 0:
        raise ValueError(
            f"sample_weight needs a positive {split} target weight"
        )
    return weights / maximum


def batches(
    grid, count: int, context: int, block: int, starts: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Normalizes over scored occurrences, counting repeated labels per lead."""
    weights = getattr(grid, "weights", None)
    if weights is None:
        return torch.from_numpy(np.flatnonzero(starts)), None

    # Ignore labels outside the selected windows even when computing the
    # normalization scale. Each start adds coverage for exactly block dates.
    values = weights[:, context:count].copy()
    coverage = np.zeros((len(starts), values.shape[1] + 1), dtype=np.int64)
    coverage[:, :-block] += starts
    coverage[:, block:] -= starts
    np.cumsum(coverage, axis=1, out=coverage)
    values[coverage[:, :-1] == 0] = 0
    values = _relative(values, "training")
    windows = torch.from_numpy(values).unfold(1, block, 1)
    mass = windows.sum(dim=2).numpy()
    active = starts & (mass > 0)
    # Keep one denominator across batches, including singleton batches.
    # Normalize the compact source before unfolding to avoid copying windows.
    values /= mass[active].mean() / block
    return torch.from_numpy(np.flatnonzero(active)), windows


def mean(
    loss: torch.Tensor,
    weights: torch.Tensor | None,
    sample: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Averages levels within a target, then applies its training weight."""
    if weights is None:
        return loss.mean()
    if loss.ndim == 3:
        loss = loss.mean(dim=-1)
    return (loss * weights[sample].to(loss)).mean()


def validation(grid, splits: list[tuple[int, int]]) -> np.ndarray | None:
    """Returns unit-sum weights over held-out targets, excluding any bridge."""
    weights = getattr(grid, "weights", None)
    if weights is None or not splits:
        return None
    values = _relative(weights[:, splits[0][1] :], "validation")
    return values / values.sum()
