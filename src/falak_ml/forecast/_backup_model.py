# SPDX-License-Identifier: SUL-1.0
"""Keeps a second model ready for rows whose known inputs are missing.

The second model is trained the same way without those inputs. It forecasts
only the rows that lack one.
"""

from collections import abc
import copy
import dataclasses
import functools
from typing import TypeVar

import pandas as pd

from falak_ml.forecast import _missing_inputs
from falak_ml.forecast import _short_series
from falak_ml.forecast.data import DataSource, read_data

# These functions are part of the predictor.
# pylint: disable=protected-access

COLUMN = "fallback"

_Method = TypeVar("_Method", bound=abc.Callable)


def reduced(config):
    """Returns the settings of the backup model."""
    known, plan = (), ()
    if set(config.known) != set(config.missing_inputs):
        lost = set(config.missing_inputs)
        known = tuple(name for name in config.known if name not in lost)
        plan = tuple(
            (lead, tuple(name for name in names if name not in lost))
            for lead, names in config.known_by_horizon
        )
    return dataclasses.replace(
        config, known=known, known_by_horizon=plan, missing_inputs=()
    )


def _second(predictor):
    """Returns the backup as a predictor of its own."""
    result = copy.copy(predictor)
    result._config = reduced(predictor._config)
    if predictor._fit is not None:
        result._fit = predictor._fit.backup
    return result


def paired(method: _Method) -> _Method:
    """Applies a change to the main model and to its backup, or to neither."""

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        names = self._config.missing_inputs
        if not names:
            return method(self, *args, **kwargs)
        inner = copy.copy(self)
        result = method(inner, *args, **kwargs)
        try:
            second = method(_second(self), *args, **kwargs)
        except ValueError as error:
            listed = ", ".join(names)
            raise ValueError(
                f"Backup model without {listed}: {error}"
            ) from error
        target = self if result is inner else result
        target._config = result._config
        target._fit = dataclasses.replace(result._fit, backup=second._fit)
        return target

    return call


def _picked(frame: pd.DataFrame, keys: pd.MultiIndex, used: bool):
    """Keeps the forecasts that one of the two models is responsible for."""
    rows = pd.MultiIndex.from_frame(frame[["unique_id", "ds"]])
    return frame[rows.isin(keys) == used].assign(**{COLUMN: used})


def _combined(predictor, source: pd.DataFrame | None, run: abc.Callable):
    """Forecasts the rows with a missing input with the backup model.

    A later date can depend on the gap too, because some models feed their
    earlier forecasts into the next ones. It still knows its own inputs, so
    the main model forecasts it, with the average of the series in the gap.
    """
    config, state = predictor._config, predictor._state
    grid = _short_series.grid(state)
    gaps = _missing_inputs.find(config, config.missing_inputs, source, grid)
    lost = gaps.lost
    keys = pd.MultiIndex.from_frame(grid[lost])
    parts = []
    if not lost.all():
        main = copy.copy(predictor)
        main._config = dataclasses.replace(config, missing_inputs=())
        rows = gaps.filled(_short_series.panel(state)) if lost.any() else source
        parts.append(_picked(run(main, rows), keys, False))
    if lost.any():
        second = _second(predictor)
        rows = source if second._config.known else None
        parts.append(_picked(run(second, rows), keys, True))
    result = pd.concat(parts).sort_index()
    if not result.index.equals(pd.RangeIndex(len(result))):
        raise ValueError("Main and backup forecasts cover different rows")
    return result


def covered(method: _Method) -> _Method:
    """Uses the backup model for forecasts that lack an input."""

    @functools.wraps(method)
    def call(self, future: DataSource | None = None, **options):
        if not self._config.missing_inputs:
            return method(self, future, **options)
        source = None if future is None else read_data(future)

        def run(predictor, rows):
            given = dict(options)
            # The backup can lack a model that needs the missing inputs.
            absent = set(self._state.members) - set(predictor._state.members)
            if options.get("model") in absent:
                given["model"] = "ensemble"
            return method(predictor, rows, **given)

        return _combined(self, source, run)

    return call


def members(predictor, future: DataSource | None, votes: abc.Container):
    """Forecasts with every member, for a blend whose votes change.

    Returns:
        One frame per member, and the rows where a member with votes used
        the backup model, or None without one.
    """
    frames, lost = {}, None
    for name in predictor._state.members:
        frame = predictor.predict(future, model=name).assign(model=name)
        if COLUMN in frame:
            marks = frame.pop(COLUMN)
            if name in votes:
                lost = marks if lost is None else lost | marks
        frames[name] = frame
    return frames, lost
