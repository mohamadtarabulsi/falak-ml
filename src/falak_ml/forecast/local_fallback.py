# SPDX-License-Identifier: SUL-1.0
"""Isolates numerical failures when forecasting independent local series."""

import dataclasses
import logging

import numpy as np
import pandas as pd

from falak_ml.forecast import _output
from falak_ml.forecast import _per_series
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _regression_releases
from falak_ml.forecast import _shared
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation

_KEYS = ["unique_id", "ds"]
_LOG = logging.getLogger(__name__)


def _validate(history, future, freq):
    """Checks the complete panel before deciding which models to run."""
    _regression_features.aligned_panel(history, future, freq, calendar=False)
    _regression_releases.checked(history, future, use_known=True)
    origin = pd.Timestamp(
        future.attrs.get("forecast_origin", future["ds"].min())
    )
    for frame in (history, future):
        if "forecast_inputs" in frame.attrs:
            raise ValueError("Local models accept only known covariates")
    if "forecast_releases" in future.attrs:
        stamps = pd.DatetimeIndex(future.attrs["forecast_releases"])
        if len(stamps) != len(future) or not (stamps < origin).all():
            raise ValueError("Input releases must precede the origin")
    return origin


def _subset(frame, locations):
    """Sorts one series and applies the same permutation to its releases."""
    rows = frame.iloc[locations]
    order = locations[rows["ds"].to_numpy().argsort()]
    part = frame.iloc[order].reset_index(drop=True)
    for key in ("forecast_releases", "forecast_known_at"):
        if key in frame.attrs:
            stamps = frame.attrs[key]
            if isinstance(stamps, pd.Series):
                stamps = stamps.array
            part.attrs[key] = _shared.Shared(stamps[index] for index in order)
    return part


@dataclasses.dataclass(frozen=True)
class _Fallback:
    """Applies a seasonal fallback independently on each released history."""

    model: Forecaster
    period: int
    min_history: int
    constant: bool

    def _one(self, history, future, freq, origin):
        result = future[_KEYS].copy()
        result.attrs.clear()
        values = history["y"].to_numpy(dtype=float, copy=True)
        if len(values) < self.min_history:
            reason = "short_history"
        elif self.constant and np.all(values == values[0]):
            reason = "constant"
        else:
            try:
                raw = self.model(history, future, freq=freq)
            except _per_series.RECOVERABLE as error:
                reason = type(error).__name__
            else:
                result["prediction"] = _output.aligned(result, raw)
                result["fallback"] = None
                return result
        period = self.period if len(values) >= self.period else 1
        _LOG.warning(
            "Using lag %d for series %r at %s due to %s",
            period,
            result["unique_id"].iloc[0],
            origin,
            reason,
        )
        result["prediction"] = np.resize(values[-period:], len(result))
        result["fallback"] = reason
        return result

    def __call__(self, history, future, *, freq):
        origin = _validate(history, future, freq)
        observed = history.groupby("unique_id", observed=True).indices
        requested = future.groupby("unique_id", observed=True).indices
        outputs = [
            self._one(
                _subset(history, rows),
                _subset(future, requested[key]),
                freq,
                origin,
            )
            for key, rows in observed.items()
        ]
        return pd.concat(outputs, ignore_index=True)


def local_fallback(
    model: Forecaster,
    *,
    period: int = 1,
    min_history: int = 1,
    constant: bool = False,
) -> Forecaster:
    """Repeats released observations after an isolated numerical failure.

    Args:
        model: Independent univariate point forecaster to run per series.
        period: Length of the cycle to repeat, falling back to one for
            histories shorter than this cycle.
        min_history: Minimum released observations required to try the model.
        constant: Whether to bypass fitting on a constant history.

    Returns:
        A forecaster with a fallback reason column and a warning per skipped
        or failed series. Recovery covers models that find no usable fit
        (NoFitError), linear algebra errors, floating point errors and
        overflow during the model call.
    """
    if not callable(model) or isinstance(model, _Fallback):
        raise TypeError("Expected one unwrapped local forecaster")
    if not isinstance(constant, bool):
        raise TypeError("constant must be a boolean")
    return _Fallback(
        model,
        _validation.positive(period, "period"),
        _validation.positive(min_history, "min_history"),
        constant,
    )
