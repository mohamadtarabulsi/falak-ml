# SPDX-License-Identifier: SUL-1.0
"""Advance grouped lag statistics from observed or predicted targets."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import columnar_spec
from falak_ml.forecast._regression_features import Array as _Array
from falak_ml.forecast._regression_features import Features as _Legacy
from falak_ml.forecast.lags import _History


def _reduce(values: _Array, stat: str) -> _Array:
    """Apply the same definitions as lag_features to a single window per ID."""
    if stat == "std":
        return values.std(axis=1, ddof=1)
    if stat.startswith("q"):
        return np.quantile(values, float(stat[1:]), axis=1)
    return getattr(values, stat)(axis=1)


def _moments(running: _Array, latest: _Array) -> _Array:
    """Update count, mean and centered sum of squares via Welford's method."""
    if not running.size:
        return running
    count, mean = running[:, :2].T
    delta = latest - mean
    updated = mean + delta / (count + 1)
    if running.shape[1] == 2:
        return np.column_stack((count + 1, updated))
    return np.column_stack(
        (count + 1, updated, running[:, 2] + delta * (latest - updated))
    )


@dataclasses.dataclass(frozen=True)
class Features:
    """Produce a common lag design across training, updates and prediction."""

    config: columnar_spec.Features

    @property
    def width(self) -> int:
        """Minimum prefix length and maximum tail needed to advance one step."""
        spec = self.config
        prefix = spec.offset + int("std" in spec.prefix)
        return max((prefix, *spec.lags, *(w.span for w in spec.windows)))

    @property
    def names(self) -> tuple[str, ...]:
        """List the target features in training order."""
        spec = self.config
        names = [f"lag{lag}" for lag in spec.lags]
        for window in spec.windows:
            names.extend(window.name(stat) for stat in spec.fixed)
        names.extend(f"expanding_{stat}" for stat in spec.prefix)
        if spec.ewm is not None:
            names.append("ewm_mean")
        return tuple(names)

    @property
    def same_units(self) -> tuple[bool, ...]:
        """Marks the columns in units of the target, here all of them."""
        return (True,) * len(self.names)

    def history(self, values: _Array) -> _Array:
        """Calculate complete features through the first unseen target date."""
        size, count = values.shape
        width = self.width
        output = np.empty((size, count + 1 - width, len(self.names)))
        spec = self.config
        for index, lag in enumerate(spec.lags):
            output[:, :, index] = values[:, width - lag : count + 1 - lag]
        # Reserve the final forecast origin. Positive offsets keep the padding
        # out of all reductions. The training mask checks release times by ID.
        matrix = np.pad(values, ((0, 0), (0, 1)))
        history = _History(pd.DataFrame(), matrix, None)
        start = len(spec.lags)
        for window in spec.windows:
            block = history.rolling(window, spec.fixed)
            for feature in block.values():
                output[:, :, start] = feature.reshape(matrix.shape)[:, width:]
                start += 1
        for feature in history.cumulative(spec).values():
            output[:, :, start] = feature.reshape(matrix.shape)[:, width:]
            start += 1
        return output

    def advance(
        self, values: _Array, previous: _Array, running: _Array
    ) -> tuple[_Array, _Array]:
        """Compute the next feature vector using just the new bounded tail."""
        spec = self.config
        columns = [values[:, -lag] for lag in spec.lags]
        for window in spec.windows:
            sample = values[:, -window.span :: window.period][
                :, : window.length
            ]
            columns.extend(_reduce(sample, stat) for stat in spec.fixed)

        latest = values[:, -spec.offset]
        updated = _moments(running, latest)
        for stat in spec.prefix:
            old = previous[:, len(columns)]
            if stat == "mean":
                result = updated[:, 1]
            elif stat == "std":
                result = np.sqrt(updated[:, 2] / (updated[:, 0] - 1))
            elif stat == "sum":
                result = old + latest
            elif stat == "max":
                result = np.maximum(old, latest)
            else:
                result = np.minimum(old, latest)
            columns.append(result)
        if spec.ewm is not None:
            alpha = float(spec.ewm)
            columns.append(alpha * latest + (1 - alpha) * previous[:, -1])
        return np.column_stack(columns), updated


def initialize(spec: Features | _Legacy, values: _Array) -> _Array:
    """Seed count and moments separately for each series in a length group."""
    if isinstance(spec, _Legacy) or not {"mean", "std"}.intersection(
        spec.config.prefix
    ):
        return np.empty((len(values), 0))
    count = values.shape[1] + 1 - spec.config.offset
    prefix = values[:, :count]
    with np.errstate(over="ignore", invalid="ignore"):
        mean = prefix.mean(axis=1)
        state = [np.full(len(values), count), mean]
        if "std" in spec.config.prefix:
            state.append(np.square(prefix - mean[:, None]).sum(axis=1))
    running = np.column_stack(state)
    if not np.isfinite(running).all():
        raise ValueError("Nonfinite expanding moments, rescale the input")
    return running


def step(
    spec: Features | _Legacy,
    values: _Array,
    previous: _Array,
    running: _Array,
) -> tuple[_Array, _Array]:
    """Advance private state without modifying the caller's last origin."""
    if isinstance(spec, _Legacy):
        return spec.advance(values, previous), running
    with np.errstate(over="ignore", invalid="ignore"):
        current, updated = spec.advance(values, previous, running)
    with errors.checking("predict"):
        if not np.isfinite(current).all() or not np.isfinite(updated).all():
            raise ValueError("Nonfinite lag feature, rescale the input")
    return current, updated
