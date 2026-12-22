# SPDX-License-Identifier: SUL-1.0
"""Builds masked inputs for the same neural rollout used by predict()."""

from __future__ import annotations

import dataclasses

import numpy as np

from falak_ml.forecast import _neural_categories as compact
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_features as features

# Reference inputs must use exactly the fitted vocabulary and channel layout.
# pylint: disable=protected-access


@dataclasses.dataclass(frozen=True)
class Players:
    """Maps target lags and entire covariate paths to distinct players."""

    labels: list[tuple[str, str]]
    targets: np.ndarray
    channels: np.ndarray


def players(
    schema: _ragged.Schema,
    grid: features.Panel,
    lag_block: int,
    vary_static: bool,
) -> Players:
    """Keeps calendars, past-observation flags and dummy groups intact."""
    context = grid.targets.shape[1]
    lag_block = min(context, lag_block)
    labels = []
    for start in range(1, context + 1, lag_block):
        end = min(context, start + lag_block - 1)
        name = f"lag_{start}" if start == end else f"lag_{start}_{end}"
        labels.append(("target", name))
    targets = np.arange(context - 1, -1, -1) // lag_block
    # -1 points to an always-on slot at the end of each inclusion mask.
    channels = np.full(grid.known.shape[1:], -1, dtype=int)
    for index, name in enumerate(schema.known):
        channels[:context, index] = len(labels)
        labels.append(("known_history", name))
        channels[context:, index] = len(labels)
        labels.append(("known_future", name))

    # Work backwards from the fixed columns to skip any calendar encoding.
    fixed = [(key, 1) for key in schema.static]
    fixed.extend(compact.widths(schema))
    offset = channels.shape[1] - sum(size for _, size in fixed)
    if schema.past:
        begin = offset - len(schema.past) - 1
        for index, name in enumerate(schema.past, begin):
            channels[:context, index] = len(labels)
            labels.append(("past", name))
    if vary_static:
        for key, size in fixed:
            channels[:, offset : offset + size] = len(labels)
            labels.append(("static", key))
            offset += size
    return Players(labels, targets, channels)


@dataclasses.dataclass(frozen=True)
class Reference:
    """Consecutive windows sampled from released observed histories."""

    targets: np.ndarray
    channels: np.ndarray


@dataclasses.dataclass(frozen=True)
class History:
    """A sorted panel with a single global index for gathering windows."""

    targets: np.ndarray
    channels: np.ndarray
    bounds: dict[str, tuple[int, int]]

    @classmethod
    def build(cls, fitted, data) -> History:
        """Encodes background observations with the fitted categories."""
        schema = fitted.fields
        frame, _ = pooled.checked_history(
            data,
            schema.freq,
            schema.known,
            schema.static,
            tuple(key for key, _ in schema.vocabulary),
            schema.past,
        )
        pooled._encode(frame, schema)
        bounds = {}
        start = 0
        for key, size in frame.groupby("unique_id", sort=False).size().items():
            bounds[key] = (start, start + size)
            start += size
        return cls(
            frame["y"].to_numpy(dtype=float),
            pooled._channels(frame, schema, fitted.recipe.calendar, True),
            bounds,
        )

    def sample(
        self,
        fitted,
        steps: int,
        key: str,
        vary_static: bool,
        limit: int,
        seed: int,
    ) -> Reference:
        """Samples complete windows uniformly without crossing ID boundaries."""
        context = fitted.recipe.context
        shift = fitted.recipe.output_chunk_shift
        width = len(fitted.fields.known)
        # Leave one newer observation when a context needs no future inputs.
        span = context + (shift + steps if width else 1)
        bounds = (
            list(self.bounds.values()) if vary_static else [self.bounds[key]]
        )
        counts = np.cumsum([max(0, b - a - span + 1) for a, b in bounds])
        total = int(counts[-1])
        if total == 0:
            raise ValueError(
                f"No background windows for {key}. Need {span} consecutive "
                "observations in an eligible series."
            )

        if limit < total:
            offsets = np.random.default_rng(seed).choice(
                total, size=limit, replace=False
            )
        else:
            offsets = np.arange(total)
        groups = np.searchsorted(counts, offsets, side="right")
        starts = np.array([a for a, _ in bounds])[groups]
        starts += offsets - np.r_[0, counts[:-1]][groups]
        rows = starts[:, None] + np.arange(context)
        # Future flags and dates are held fixed by the inclusion mask. Static
        # features keep their encoded values throughout each sampled window.
        values = np.broadcast_to(
            self.channels[starts, None, :],
            (len(starts), context + steps, self.channels.shape[1]),
        ).copy()
        values[:, :context] = self.channels[rows]
        if width:
            ahead = starts[:, None] + context + shift + np.arange(steps)
            values[:, context:, :width] = self.channels[ahead, :width]
        return Reference(self.targets[rows], values)


def masked(
    grid: features.Panel,
    position: int,
    groups: Players,
    reference: Reference,
    subsets: tuple[int, ...],
) -> features.Panel:
    """Constructs one batched forecast per coalition and reference pair."""
    flags = [1 << index for index in range(len(groups.labels))]
    included = np.array(
        [[bool(bits & flag) for flag in flags] + [True] for bits in subsets]
    )
    count = len(subsets) * len(reference.targets)

    def mix(mapping, foreground, background):
        mixed = np.where(
            included[:, None, mapping], foreground[position], background
        )
        return mixed.reshape(count, *mapping.shape)

    rows = np.arange(grid.horizon) + position * grid.horizon
    keys = grid.keys.iloc[np.tile(rows, count)].reset_index(drop=True)
    return features.Panel(
        mix(groups.targets, grid.targets, reference.targets),
        mix(groups.channels, grid.known, reference.channels),
        keys,
        grid.horizon,
    )
