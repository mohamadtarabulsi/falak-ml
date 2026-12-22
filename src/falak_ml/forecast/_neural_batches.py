# SPDX-License-Identifier: SUL-1.0
"""Builds reusable overlapping tensor views and selects eligible starts."""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np
import torch

from falak_ml.forecast import _neural_weights
from falak_ml.forecast import _neural_windows


@dataclasses.dataclass(frozen=True, eq=False)
class WindowBatches:
    """Stores views onto each training sequence and a compact start index."""

    targets: torch.Tensor
    known: torch.Tensor
    validation: list[tuple[int, int]]
    valid: torch.Tensor
    weights: torch.Tensor | None
    selection: str = ""

    @property
    def width(self) -> int:
        """Returns the number of start positions per padded series."""
        return self.targets.shape[1]

    @classmethod
    def build(cls, recipe, grid, frame) -> WindowBatches:
        """Excludes validation labels before unfolding."""
        length = recipe.context + recipe.output_chunk_shift + recipe.block_size
        series, count = grid.targets.shape
        layout = getattr(grid, "layout", (0, 0))
        lengths = getattr(grid, "lengths", np.full(series, count))
        padding = count - lengths
        validation = _neural_windows.splits(
            frame,
            recipe.validation_windows,
            recipe.block_size,
            grid.known.shape[2] > 7 * recipe.calendar + sum(layout),
            recipe.output_chunk_shift,
        )
        if validation:
            count = validation[0][0]
        windows = count - length + 1
        if windows <= padding.max():
            key = np.unique(frame["unique_id"])[padding.argmax()]
            raise ValueError(
                f"Training needs at least {length} periods per series before "
                f"any validation. {key} has {count - padding.max()}"
            )
        valid, weights = _neural_weights.batches(
            grid,
            count,
            recipe.context + recipe.output_chunk_shift,
            recipe.block_size,
            recipe.training_mask(windows, padding),
        )
        targets = torch.from_numpy(grid.targets[:, :count]).unfold(1, length, 1)
        known = torch.from_numpy(grid.known[:, :count])
        known = known.unfold(1, length, 1).transpose(2, 3)
        return cls(targets, known, validation, valid, weights)

    def rows(self, grid) -> list[np.ndarray]:
        """Returns the inputs of each series up to the first held-out date."""
        series, windows, length = self.targets.shape
        count = grid.targets.shape[1]
        lengths = getattr(grid, "lengths", np.full(series, count))
        stop = windows + length - 1
        return [
            values[count - size : stop]
            for values, size in zip(grid.known, lengths, strict=True)
        ]

    def subset(self, recipe, grid, positions: np.ndarray) -> WindowBatches:
        """Recomputes target weights over just the selected occurrences."""
        mask = np.zeros(self.targets.shape[:2], dtype=bool)
        mask.flat[self.valid.numpy()[positions]] = True
        label = recipe.context + recipe.output_chunk_shift
        count = mask.shape[1] + label + recipe.block_size - 1
        valid, weights = _neural_weights.batches(
            grid, count, label, recipe.block_size, mask
        )
        digest = hashlib.sha256(valid.numpy().astype("<i8")).hexdigest()
        return dataclasses.replace(
            self, valid=valid, weights=weights, selection=digest
        )

    def gather(self, indices, context: int, shift: int):
        """Omits skipped dates from both the labels and the feature inputs."""
        targets = self.targets[indices]
        known = self.known[indices]
        if shift:
            label = context + shift
            targets = torch.cat(
                (targets[..., :context], targets[..., label:]), -1
            )
            known = torch.cat(
                (known[..., :context, :], known[..., label:, :]), -2
            )
        return targets, known

    def example(
        self, index: int, context: int, layout: tuple[int, int], shift: int
    ):
        """Copies one sample and masks future observed-only channels."""
        pair = divmod(int(self.valid[index]), self.targets.shape[1])
        values, channels = self.gather(pair, context, shift)
        values, channels = values.clone(), channels.clone()
        width = channels.shape[-1] - sum(layout)
        channels[context:, width : width + layout[0]] = 0
        target = values[context:]
        weight = (
            torch.ones_like(target)
            if self.weights is None
            else self.weights[pair].clone()
        )
        return {
            "history": values[:context],
            "target": target,
            "past_features": channels[:context],
            "future_features": channels[context:],
            "weight": weight,
        }
