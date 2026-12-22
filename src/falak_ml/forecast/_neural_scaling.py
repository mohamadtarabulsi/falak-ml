# SPDX-License-Identifier: SUL-1.0
"""Keeps the unit and the offset of side inputs out of neural forecasts.

A network holds a center and a factor for each input channel, measured once
on its training rows. They belong to its state, so archives, training
checkpoints, copies and fine-tuned models carry them with the weights.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

from falak_ml.forecast import _neural_panel as pooled

KEY = "scaling._extra_state"


@dataclasses.dataclass(frozen=True)
class Columns:
    """Positions of the numeric channels. Calendars, flags, labels are left."""

    width: int
    known: slice
    past: slice
    static: slice

    def any(self) -> bool:
        """Tells whether there is a numeric channel at all."""
        parts = (self.known, self.past, self.static)
        return any(part.start < part.stop for part in parts)

    @classmethod
    def locate(cls, recipe, width, categories, layout) -> Columns:
        """Finds them in the order known, calendar, past, flag and static."""
        side = width - sum(layout)
        labels = sum(size for _, size in categories)
        if recipe.static_embeddings:
            labels = len(categories)
        fixed = width - layout[1]
        return cls(
            width,
            slice(0, side - 7 * recipe.calendar),
            slice(side, fixed - bool(layout[0])),
            slice(fixed, width - labels),
        )

    @classmethod
    def of(cls, recipe, fields) -> Columns:
        """Finds the channels of a fitted schema."""
        layout = pooled.layout(fields)
        width = len(fields.known) + 7 * recipe.calendar + sum(layout)
        return cls.locate(recipe, width, pooled.categories(fields), layout)


def _step(rows: list[np.ndarray], part: slice) -> np.ndarray:
    """Finds the size of a change between dates, for series that move little.

    Columns of zeros and ones have a step of one. A low quantile keeps one
    series with large numbers from flattening the column of all others.
    """
    sizes = []
    for row in rows:
        steps = np.diff(row[:, part], axis=0)
        count = np.count_nonzero(steps, axis=0)
        sizes.append(
            np.sqrt((steps**2).sum(axis=0) / np.where(count, count, np.nan))
        )
    sizes = np.stack(sizes)
    sizes[0, np.isnan(sizes).all(axis=0)] = 0
    return np.nanquantile(sizes, 0.1, axis=0)


def _measure(rows: list[np.ndarray], columns: Columns) -> np.ndarray:
    """Returns the center and the factor of every channel."""
    result = np.stack([np.zeros(columns.width), np.ones(columns.width)])
    for part in (columns.known, columns.past, columns.static):
        if part.start == part.stop:
            continue
        values = np.concatenate([row[:, part] for row in rows])
        center = np.median(values, axis=0)
        # The mean distance changes little with a few extreme values.
        spread = np.abs(values - center).mean(axis=0)
        if part is columns.known:
            spread = _step(rows, part)
        moved = (np.ptp(values, axis=0) > 0) & (spread > 0)
        result[0, part] = center
        result[1, part] = np.divide(
            1.0, spread, out=np.zeros_like(spread), where=moved
        )
    return result


class SignedLog(nn.Module):
    """The input transform of networks saved without their own statistics."""

    def __init__(self, columns: Columns):
        super().__init__()
        self.columns = columns

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Compresses large past and static values."""
        values = values.clone()
        for part in (self.columns.past, self.columns.static):
            raw = values[..., part]
            values[..., part] = raw.sign() * raw.abs().log1p()
        return values


class Scaling(SignedLog):
    """Shifts and scales each channel by numbers from the training rows.

    A factor of zero belongs to a channel without any change in training. The
    network learned nothing about it, so it ignores the channel.
    """

    def __init__(self, columns: Columns):
        super().__init__(columns)
        # Kept apart from the weights in 64 bits: a large offset needs them,
        # and some devices do not have them.
        self.statistics = torch.zeros(
            2, columns.width, dtype=torch.float64, device="cpu"
        )

    def get_extra_state(self) -> torch.Tensor:
        """Stores the numbers with the state of the network."""
        return self.statistics

    def set_extra_state(self, state: torch.Tensor) -> None:
        """Takes over the numbers of an earlier network."""
        self.statistics = state

    def fit(self, rows: list[np.ndarray]) -> None:
        """Measures every channel that has not changed in training so far."""
        measured = torch.from_numpy(_measure(rows, self.columns))
        new = self.statistics[1] == 0
        self.statistics = torch.where(new, measured, self.statistics)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Returns inputs that do not depend on their unit or offset."""
        center, factor = self.statistics
        return super().forward((values - center) * factor)


def attach(network: nn.Module, columns: Columns, names) -> None:
    """Adds the transform that fits the names in a network's saved state."""
    if KEY not in names:
        network.scaling = SignedLog(columns)
    elif columns.any():
        network.scaling = Scaling(columns)


def prepare(
    network: nn.Module,
    recipe,
    grid,
    rows: list[np.ndarray],
    initial: nn.Module | None,
) -> None:
    """Takes over an earlier network, then measures what is new to it."""
    columns = Columns.locate(
        recipe,
        grid.known.shape[2],
        getattr(grid, "categories", ()),
        getattr(grid, "layout", (0, 0)),
    )
    state = {KEY: None} if initial is None else initial.state_dict()
    attach(network, columns, state)
    if initial is not None:
        network.load_state_dict(state)
    if isinstance(getattr(network, "scaling", None), Scaling):
        network.scaling.fit(rows)


def adopt(network: nn.Module, recipe, fields) -> None:
    """Gives a network from an earlier version the transform it had there."""
    if not hasattr(network, "scaling"):
        attach(network, Columns.of(recipe, fields), ())


def stored(network: nn.Module, names) -> dict[str, torch.Tensor]:
    """Returns the state to look for in a training checkpoint.

    Without statistics in the file, an earlier version began this fit. The
    network then keeps the transform that its weights have seen.
    """
    scaling = getattr(network, "scaling", None)
    if isinstance(scaling, Scaling) and "last." + KEY not in names:
        network.scaling = SignedLog(scaling.columns)
    return network.state_dict()


def apply(network: nn.Module, values: torch.Tensor) -> torch.Tensor:
    """Transforms side inputs in their original units for this network."""
    scaling = getattr(network, "scaling", None)
    return values if scaling is None else scaling(values)


def withhold(
    network: nn.Module, values: torch.Tensor, context: int
) -> torch.Tensor:
    """Hides past inputs after the origin from the blocks that follow.

    A later block meets the average over the context of its series there,
    because the network has learned from observed values only. Networks
    without their own statistics take zeros, as they did when saved.
    """
    observed, fixed = network.layout
    if not observed:
        return values
    stop = values.shape[2] - fixed
    start = stop - observed
    usual = values[:, :context, start:stop].mean(dim=1, keepdim=True)
    if not isinstance(network.scaling, Scaling):
        usual = torch.zeros_like(usual)
    future = values[:, context:]
    usual = usual.expand(-1, future.shape[1], -1)
    future = torch.cat(
        (future[:, :, :start], usual, future[:, :, stop:]), dim=2
    )
    return torch.cat((values[:, :context], future), dim=1)
