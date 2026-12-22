# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/dataprocessing/transformers/diff.py (Diff.ts_inverse_transform)
# Changes: restore held-out paths with final training anchors, align labels,
# allow broadcasting a single history and propagate each contributing release.
"""Invertible changes of scale and seasonal differences on component paths."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._validation import positive
from falak_ml.forecast.component_transform import (
    _Block,
    ComponentTransform,
    fit_component_transform,
)
from falak_ml.forecast.components import Components
from falak_ml.forecast.panel import _calendar, _timestamps


def _resolved(data, freq):
    """Resolves implicit releases and checks the grid even for explicit ones."""
    block = _Block.read(data, freq, ())
    dates = data.dates
    if not _calendar(dates[0], len(dates), freq).equals(dates):
        raise ValueError("Expected regular dates matching freq")
    return Components(
        block.values,
        dates=dates,
        components=data.components,
        available_at=block.releases,
        static=data.static,
    )


def _history(data, origin, freq):
    """Stops at the first unreleased component, including interior holes."""
    source = _resolved(data, freq)
    late = source.available_at.max(axis=1) >= origin
    if late.iat[0]:
        raise ValueError("Expected a nonempty released prefix")
    if late.any():
        return source.select(end=source.dates[late.argmax() - 1])
    return source


def _prepend(anchor, data):
    """Broadcasts one known history or pairs simulations by draw index."""
    count = anchor.shape[0]
    if anchor.shape[2] not in (1, data.shape[2]):
        raise ValueError("Expected matching draws for stochastic history")
    aligned = anchor.select(components=data.components)
    seeds = np.broadcast_to(aligned.to_array(), (count, *data.shape[1:]))
    values = np.concatenate([seeds, data.to_array()])
    releases = np.concatenate([aligned.available_at, data.available_at])
    return Components(
        values,
        dates=anchor.dates.append(data.dates),
        components=data.components,
        available_at=releases,
        static=data.static,
    )


@dataclasses.dataclass(frozen=True)
class _Difference:
    """One seasonal lag with separate training and forecast initial values."""

    head: Components
    tail: Components

    def transform(self, data):
        """Differences a complete extension of the training calendar."""
        return _prepend(self.tail, data).diff(periods=self.tail.shape[0])

    def restore(self, data, *, training):
        """Integrates interleaved paths with their latest dependencies."""
        anchor = self.head if training else self.tail
        lag = anchor.shape[0]
        combined = _prepend(anchor, data)
        values = combined.to_array()
        releases = combined.available_at.to_numpy(copy=True)
        with np.errstate(over="ignore", invalid="ignore"):
            for i in range(lag):
                values[i::lag] = np.cumsum(values[i::lag], axis=0)
                releases[i::lag] = np.maximum.accumulate(
                    releases[i::lag], axis=0
                )
        start = 0 if training else lag
        return Components(
            values[start:],
            dates=combined.dates[start:],
            components=data.components,
            available_at=releases[start:],
            static=data.static,
        )


@dataclasses.dataclass(frozen=True)
class ComponentPipeline:
    """A sequence of reversible transforms fitted as of one issue time.

    Attributes:
        origin: Exclusive publication cutoff.
        freq: Calendar used during both training and forecast reconstruction.
        training: Transformed observations, after removing lag prefixes.
    """

    origin: pd.Timestamp
    freq: str
    training: Components
    _steps: tuple[ComponentTransform | _Difference, ...] = dataclasses.field(
        repr=False
    )

    def _check(self, data, *, training):
        """Requires a full grid including any unpublished bridge."""
        if set(data.components) != set(self.training.components):
            raise ValueError("Expected the training component labels")
        if training:
            return
        end = self.training.dates[-1]
        grid = _calendar(end, data.shape[0] + 1, self.freq)[1:]
        if not grid.equals(data.dates):
            raise ValueError("Expected consecutive dates after training")

    def transform_future(self, data: Components) -> Components:
        """Transforms observations starting immediately after training.

        Uses the fitted scales and lag anchors without updating them.
        Unreleased observations retain their release times or later ones.
        """
        result = _resolved(data, self.freq)
        self._check(result, training=False)
        for step in self._steps:
            result = step.transform(result)
        return result

    def inverse_transform(self, data: Components) -> Components:
        """Restores the full training grid or consecutive out-of-sample paths.

        Include every bridge step between the last released observation
        and first forecast date. For a history with multiple samples, keep
        their original count and order when inverting differences. One
        deterministic history can anchor any number of forecast samples.
        """
        result = _resolved(data, self.freq)
        training = result.dates.equals(self.training.dates)
        self._check(result, training=training)
        for step in reversed(self._steps):
            if isinstance(step, _Difference):
                result = step.restore(result, training=training)
            else:
                result = step.inverse_transform(result)
        return result


def _fit_step(data, spec, origin, freq):
    """Fits one step and computes the next training grid."""
    if isinstance(spec, (int, np.integer)):
        lag = positive(spec, "lag")
        transformed = data.diff(periods=lag)
        step = _Difference(
            data.select(end=data.dates[lag - 1]),
            data.select(start=data.dates[-lag]),
        )
        return step, transformed
    if isinstance(spec, str):
        spec = {"transformer": spec}
    keys = {"transformer", "components", "joint", "power"}
    if (
        not isinstance(spec, abc.Mapping)
        or "transformer" not in spec
        or not keys.issuperset(spec)
    ):
        raise ValueError("Expected a lag, transform name or transform mapping")
    fitted = fit_component_transform(data, origin=origin, freq=freq, **spec)
    return fitted, fitted.transform(data)


def fit_component_pipeline(
    data: Components,
    steps: abc.Sequence[int | str | abc.Mapping[str, Any]],
    *,
    origin: Any,
    freq: str = "D",
) -> ComponentPipeline:
    """Fits ordered transforms and differencing lags on released paths.

    Args:
        data: Regular component observations. Training ends before the
            first date with any component unpublished at the cutoff.
        steps: Nonempty sequence. Positive integers difference every
            component by that lag. Names fit built-in transforms. A mapping
            specifies transformer and optionally components, joint or power
            as in fit_component_transform.
        origin: Exclusive UTC publication cutoff.
        freq: Pandas frequency. Implicit releases fall one nanosecond
            before the next period.

    Returns:
        A fit with the transformed training data and reversible lag state.

    Raises:
        ValueError: Invalid steps, grid or insufficient published history.
    """
    if (
        isinstance(steps, str)
        or not isinstance(steps, abc.Sequence)
        or not steps
    ):
        raise ValueError("Expected a nonempty sequence of steps")
    cutoff = _timestamps(pd.Series([origin], name="origin")).iat[0]
    history = _history(data, cutoff, freq)
    stages = []
    for spec in steps:
        stage, history = _fit_step(history, spec, cutoff, freq)
        stages.append(stage)
    return ComponentPipeline(cutoff, freq, history, tuple(stages))
