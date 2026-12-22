# SPDX-License-Identifier: SUL-1.0
"""Prepares the released history of a panel for a pretrained network."""

import dataclasses
import warnings

import numpy as np
from numpy import typing as npt
import pandas as pd

from falak_ml.forecast import _pretrained_gaps
from falak_ml.forecast import _pretrained_units
from falak_ml.forecast import _regression_features

Array = npt.NDArray[np.float64]
_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True)
class Reads:
    """Describes what a network accepts besides complete target histories.

    Attributes:
        starts: Whether one call takes series with different first dates, as
            NaN before each start.
        known: Whether it takes inputs with future values. False ignores all
            inputs without a warning.
        past: Whether it takes inputs that are unknown after the origin.
        least: Smallest standard deviation of a target that it reads as it is.
    """

    starts: bool = False
    known: bool = True
    past: bool = False
    least: float = 1e-3


@dataclasses.dataclass(frozen=True)
class Inputs(_regression_features.Panel):
    """Adds past inputs to a panel and remembers the units of its targets.

    Attributes:
        past: Inputs observed up to the origin, by series, time and column.
        center: Value subtracted from each series.
        scale: Divisor of each series after that.
    """

    past: Array
    center: Array
    scale: Array

    def queries(self, size: int) -> tuple[Array, Array]:
        """Returns past and known inputs by query, column and time.

        Args:
            size: Number of consecutive series that share a query.
        """
        past, known = (
            matrix.transpose(0, 2, 1).reshape(
                (len(self.targets) // size, -1, matrix.shape[1])
            )
            for matrix in (self.past, self.known)
        )
        return past, known

    def restore(self, values: Array) -> Array:
        """Returns forecasts by series, lead and level in the data's units."""
        return values * self.scale[..., None] + self.center[..., None]


def _roles(history: pd.DataFrame) -> tuple[tuple, tuple, dict]:
    """Returns names of past and fixed inputs, with the released values."""
    payload = history.attrs.get("forecast_inputs")
    if payload is None:
        return (), (), {}
    schema, columns = payload
    fixed = schema.static + tuple(name for name, _ in schema.vocabulary)
    return schema.past, fixed, dict(columns)


def past_names(history: pd.DataFrame) -> tuple[str, ...]:
    """Returns the inputs without future values that are attached to rows."""
    return _roles(history)[0]


def _past(history: pd.DataFrame, shape: tuple[int, int], used: bool) -> Array:
    """Arranges past inputs like the targets, with NaN before each start."""
    names, _, columns = _roles(history) if used else ((), (), {})
    result = np.empty((*shape, len(names)))
    for index, name in enumerate(names):
        rows = history[_KEYS].assign(value=np.asarray(columns[name], float))
        grid = rows.pivot(index="unique_id", columns="ds", values="value")
        result[..., index] = grid.to_numpy()
    return result


def _warn(history: pd.DataFrame, past: bool) -> None:
    """Names declared inputs that cannot influence the forecast."""
    names, fixed, _ = _roles(history)
    unused = fixed if past else names + fixed
    if unused:
        listed = ", ".join(sorted(unused))
        warnings.warn(
            "This pretrained model forecasts without these inputs, because "
            f"it does not read them: {listed}.",
            stacklevel=4,
        )


def without_past(history: pd.DataFrame) -> pd.DataFrame:
    """Leaves out the inputs that a fit did not learn from and names them."""
    _warn(history, False)
    result = history.copy(deep=False)
    result.attrs.pop("forecast_inputs", None)
    return result


def _units(values: Array, least: float) -> Array:
    """Makes covariates readable. Their units don't return in a forecast."""
    rows = np.moveaxis(values, -1, 1)
    return np.moveaxis(_pretrained_units.readable(rows, least)[0], 1, -1)


def read(
    history: pd.DataFrame, future: pd.DataFrame, freq: str, reads: Reads
) -> Inputs:
    """Checks release times and builds the matrices of all series.

    Returns:
        Targets, known and past inputs in units that 32 bits can represent.
        Series that start later have NaN before their first date.
    """
    if reads.known:
        _warn(history, reads.past)
    panel = _regression_features.padded_panel(
        history, future, freq, use_known=reads.known
    )
    targets = _pretrained_gaps.fill(history, panel.targets, freq)
    past = _past(history, targets.shape, reads.past)
    targets, center, scale = _pretrained_units.readable(targets, reads.least)
    return Inputs(
        targets,
        _units(panel.known, reads.least),
        panel.keys,
        panel.horizon,
        releases=panel.releases,
        known_at=panel.known_at,
        past=_units(past, reads.least),
        center=center,
        scale=scale,
    )
