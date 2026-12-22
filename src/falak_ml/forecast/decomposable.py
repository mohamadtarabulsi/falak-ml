# SPDX-License-Identifier: SUL-1.0
"""Dated piecewise trends with Fourier cycles and scheduled events."""

from collections import abc
import dataclasses
import datetime
import numbers
import sys

import numpy as np
import pandas as pd
from scipy import special

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation

Array = features.Array
_Dates = abc.Sequence[str | datetime.date] | pd.DatetimeIndex
_Cycles = tuple[tuple[float, int], ...]
_PERIODS = {"daily": 1.0, "weekly": 7.0, "yearly": 365.2425}
_DAY = pd.Timedelta(1, unit="D")


def _number(value: float, name: str) -> float:
    """Requires a finite real value without coercing strings or booleans."""
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, (bool, np.timedelta64))
        or not -sys.float_info.max <= value <= sys.float_info.max
    ):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _changes(value: int | _Dates) -> int | tuple[pd.Timestamp, ...]:
    """Parses prespecified change times on the same UTC clock as the panel."""
    if isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.timedelta64)
    ):
        if not 0 <= value <= 256:
            raise ValueError("Expected 0 to 256 changepoints.")
        return int(value)
    if (
        not isinstance(value, (abc.Sequence, pd.DatetimeIndex))
        or isinstance(value, (str, bytes))
        or len(value) > 256
        or any(not isinstance(t, (str, datetime.date)) for t in value)
    ):
        raise ValueError("Expected a changepoint count or sequence of dates.")
    dates = pd.to_datetime(list(value), utc=True, format="mixed")
    if dates.hasnans or dates.has_duplicates:
        raise ValueError("Changepoints must be distinct valid dates.")
    return tuple(dates.tz_localize(None).sort_values())


def _cycles(values: abc.Mapping[str | float, int] | None) -> _Cycles | None:
    """Checks that cycles cannot register the same harmonic twice."""
    if values is None:
        return None
    if not isinstance(values, abc.Mapping):
        raise ValueError("seasonalities must map periods to harmonic counts.")
    cycles = []
    periods = set()
    for key, count in values.items():
        period = _number(_PERIODS.get(key, key), "Seasonal period in days")
        count = _validation.positive(count, "Harmonic count")
        if period <= 0 or len(periods) + count > 128:
            raise ValueError("Use positive periods and at most 128 harmonics.")
        for order in range(1, count + 1):
            if period / order in periods:
                raise ValueError("Seasonal cycles contain duplicate harmonics.")
            periods.add(period / order)
        cycles.append((period, count))
    return tuple(cycles)


def _seasonal(
    days: Array, training: pd.DatetimeIndex, cycles: _Cycles | None
) -> Array:
    """Builds a calendar basis at periods resolvable in released history."""
    shortest = (training[1:] - training[:-1]).min() / _DAY
    if cycles is None:
        span = days[len(training) - 1] + shortest
        cycles = tuple(
            (period, min(limit, int(np.ceil(period / (2 * shortest))) - 1))
            for period, limit in zip(_PERIODS.values(), (3, 3, 6))
            if span >= 2 * period and period > 2 * shortest
        )
    columns = [np.empty((len(days), 0))]
    for period, order in cycles:
        if period <= 2 * order * shortest:
            raise ValueError("Harmonics must span more than two sample steps.")
        phase = 2 * np.pi * ((days % period) / period)
        angles = phase[:, None] * np.arange(1, order + 1)
        columns.extend((np.sin(angles), np.cos(angles)))
    return np.column_stack(columns)


def _trend(
    dates: pd.DatetimeIndex,
    days: Array,
    size: int,
    changes: int | tuple[pd.Timestamp, ...],
) -> Array:
    """Builds continuous slope changes within the training window only."""
    span = days[size - 1]
    time = days / span
    if isinstance(changes, int):
        last = int(0.8 * (size - 1))
        indices = np.linspace(0, last, min(last, changes) + 1)
        knots = time[np.rint(indices[1:]).astype(int)]
    else:
        knots = np.array(
            [
                (stamp - dates[0]) / _DAY / span
                for stamp in changes
                if dates[0] < stamp < dates[size - 1]
            ]
        )
    hinges = np.maximum(time[:, None] - knots, 0)
    return np.column_stack((np.ones(len(days)), time, hinges))


def _events(values: Array, size: int) -> Array:
    """Scales observed regressors and drops ones constant during training."""
    training = values[:size]
    peaks = np.abs(training).max(axis=0)
    varying = training.max(axis=0) > training.min(axis=0)
    return values[:, varying] / peaks[varying]


@dataclasses.dataclass(frozen=True)
class _Decomposable(ForecasterBase):
    """Fits independent calendar regressions using the same panel schedule."""

    changes: int | tuple[pd.Timestamp, ...]
    cycles: _Cycles | None
    trend_penalty: float
    effect_penalty: float
    mode: str
    bounds: tuple[float, float] | None

    def _transform(self, targets: Array) -> tuple[Array, float]:
        """Returns targets on the fitting scale and a numerical scale factor."""
        if self.bounds:
            low, high = self.bounds
            if np.any((targets <= low) | (targets >= high)):
                raise ValueError("Targets must fall strictly inside bounds.")
            return np.log(targets - low) - np.log(high - targets), 1.0
        if self.mode == "multiplicative":
            if np.any(targets <= 0):
                raise ValueError("Multiplicative targets must be positive.")
            return np.log(targets), 1.0
        scale = float(np.max(np.abs(targets))) or 1.0
        return targets / scale, scale

    def _fit(
        self, targets: Array, known: Array, trend: Array, seasonal: Array
    ) -> Array:
        """Solves augmented least squares with an unpenalized straight line."""
        size = len(targets)
        values, scale = self._transform(targets)
        events = _events(known, size)
        design = np.column_stack((trend, seasonal, events))
        width = design.shape[1]
        penalties = np.full(width, self.effect_penalty)
        penalties[: trend.shape[1]] = self.trend_penalty
        penalties[:2] = 0
        system = np.vstack((design[:size], np.diag(np.sqrt(penalties))))
        response = np.pad(values, (0, width))
        weights, _, rank, _ = np.linalg.lstsq(system, response, rcond=None)
        if rank < width:
            raise ValueError(
                "Rank deficient fit. Increase penalties or reduce terms."
            )
        effects = []
        start = 0
        for block in (trend, seasonal, events):
            stop = start + block.shape[1]
            effects.append((block[size:] @ weights[start:stop]) * scale)
            start = stop
        prediction = np.sum(effects, axis=0)
        if self.bounds:
            low, high = self.bounds
            prediction = low + (high - low) * special.expit(prediction)
        elif self.mode == "multiplicative":
            prediction = np.exp(prediction)
            if np.any(prediction == 0):
                raise ValueError("Multiplicative prediction underflow.")
        return np.column_stack((*effects, prediction))

    def components(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Returns trend, seasonal and event effects plus final predictions.

        Pass the two frames from Panel.window to enforce release times. The
        three effects add on the identity, log or log-odds scale respectively
        for additive, multiplicative and logistic modes. Predictions always
        use the original units, including any publication-delay bridge.
        """
        panel = features.make_panel(history, future, freq, calendar=False)
        size = panel.targets.shape[1]
        if size < 2:
            raise ValueError("Trend fitting requires at least two dates.")
        dates = pd.date_range(
            history["ds"].min(),
            periods=size + panel.horizon,
            freq=_frequencies.rule(freq),
        )
        days = np.asarray((dates - dates[0]) / _DAY)
        trend = _trend(dates, days, size, self.changes)
        seasonal = _seasonal(days, dates[:size], self.cycles)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                estimates = np.vstack(
                    [
                        self._fit(y, x, trend, seasonal)
                        for y, x in zip(panel.targets, panel.known)
                    ]
                )
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            raise ValueError("Numerical failure in calendar fit.") from error
        np.asarray_chkfinite(estimates)
        result = panel.keys
        result[["trend", "seasonal", "events", "prediction"]] = estimates
        return result.sort_index()

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Returns forecasts in the runner's expected schema."""
        result = self.components(history, future, freq=freq)
        return result[["unique_id", "ds", "prediction"]]


def decomposable(
    *,
    changepoints: int | _Dates = 8,
    seasonalities: abc.Mapping[str | float, int] | None = None,
    trend_penalty: float = 0.1,
    effect_penalty: float = 1.0,
    mode: str = "additive",
    bounds: tuple[float, float] | None = None,
) -> _Decomposable:
    """Builds a regularized piecewise trend with dated seasonal effects.

    Args:
        changepoints: Count of slope changes spaced over the first 80% of
            training steps or dates fixed in advance. Use zero for a line.
        seasonalities: Maps daily, weekly, yearly or positive periods in days
            to Fourier orders. None detects cycles from sampling and history.
            An empty mapping disables seasonality.
        trend_penalty: Nonnegative squared penalty on slope changes.
        effect_penalty: Nonnegative squared penalty on Fourier and known
            covariate coefficients. Supply event indicators via known.
        mode: Additive, multiplicative (positive targets on a log scale), or
            logistic (bounded targets on a log-odds scale), in lowercase.
        bounds: Fixed lower and upper limits required only in logistic mode.

    Returns:
        A forecaster for run, backtest or predict. Its components method
        exposes effects for a given history and forecast grid.
    """
    if not isinstance(mode, str) or mode not in (
        "additive",
        "multiplicative",
        "logistic",
    ):
        raise ValueError("Expected additive, multiplicative or logistic mode.")
    if mode == "logistic":
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("Logistic mode requires two bounds.")
        low, high = (_number(x, "Bound") for x in bounds)
        if not 0 < high - low < np.inf:
            raise ValueError("Expected increasing bounds with finite span.")
        bounds = (low, high)
    elif bounds is not None:
        raise ValueError("Only logistic mode supports bounds.")
    trend_penalty = _number(trend_penalty, "trend_penalty")
    effect_penalty = _number(effect_penalty, "effect_penalty")
    if min(trend_penalty, effect_penalty) < 0:
        raise ValueError("Penalties must be nonnegative.")
    return _Decomposable(
        _changes(changepoints),
        _cycles(seasonalities),
        trend_penalty,
        effect_penalty,
        mode,
        bounds,
    )
