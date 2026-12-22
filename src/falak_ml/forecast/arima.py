# SPDX-License-Identifier: SUL-1.0
"""Conditional autoregressive integrated moving averages for regular panels."""

import dataclasses

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import signal

from falak_ml.forecast import _local_windows
from falak_ml.forecast import _per_series
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation

Array = features.Array
Order = tuple[int, int, int]
Season = tuple[int, int, int, int]

# Regular orders, seasonal orders and whether a constant is fitted.
_VALIDATED = (
    ((0, 1, 0), (0, 0, 0), False),
    ((0, 0, 0), (0, 0, 0), True),
    ((0, 1, 0), (0, 0, 0), True),
    ((1, 0, 0), (0, 0, 0), True),
    ((2, 0, 0), (0, 0, 0), True),
    ((0, 0, 1), (0, 0, 0), True),
    ((1, 0, 1), (0, 0, 0), True),
    ((0, 1, 1), (0, 0, 0), False),
    ((1, 1, 0), (0, 0, 0), False),
    ((0, 0, 0), (0, 1, 0), False),
    ((0, 0, 0), (0, 1, 0), True),
    ((0, 0, 0), (1, 0, 0), True),
    ((0, 0, 0), (0, 1, 1), False),
)
_COMPARED = (
    ((0, 1, 0), (0, 0, 0), False),
    ((0, 0, 0), (0, 0, 0), True),
    ((0, 1, 0), (0, 0, 0), True),
    ((1, 0, 0), (0, 0, 0), True),
    ((2, 0, 0), (0, 0, 0), True),
    ((1, 0, 1), (0, 0, 0), True),
    ((0, 1, 1), (0, 0, 0), False),
    ((0, 1, 1), (0, 0, 0), True),
    ((1, 1, 1), (0, 0, 0), True),
    ((0, 1, 2), (0, 0, 0), False),
    ((2, 1, 2), (0, 0, 0), False),
    ((0, 0, 0), (0, 1, 0), False),
    ((0, 0, 0), (0, 1, 0), True),
    ((0, 1, 0), (0, 1, 1), False),
    ((0, 1, 1), (0, 1, 1), False),
    ((1, 0, 0), (0, 1, 1), True),
    ((0, 1, 1), (1, 0, 0), False),
    ((0, 1, 1), (1, 0, 1), False),
)


def _orders(values: tuple, limits: tuple) -> tuple:
    """Checks orders before allocating any seasonal polynomials."""
    if not isinstance(values, (tuple, list)) or len(values) != len(limits):
        raise ValueError(f"Expected {len(limits)} order components.")
    for value, limit in zip(values, limits):
        if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.timedelta64))
            or not 0 <= value <= limit
        ):
            raise ValueError(f"Expected an integer order in [0, {limit}].")
    return tuple(map(int, values))


def _polynomial(parameters: Array, stride: int = 1) -> Array:
    """Maps partial correlations to a stable lag polynomial with unit lead."""
    coefficients = np.ones(1)
    for partial in np.tanh(parameters):
        tail = np.append(coefficients, 0.0)
        coefficients = tail - partial * tail[::-1]
    result = np.zeros(stride * len(parameters) + 1)
    result[::stride] = coefficients
    return result


@dataclasses.dataclass(frozen=True)
class _Specification:
    """Holds the nonseasonal and seasonal orders of a single fit."""

    order: Order
    season: Season
    constant: bool | None

    @property
    def loss(self) -> int:
        """Number of observations lost to differencing."""
        return self.order[1] + self.season[1] * self.season[3]

    @property
    def burn(self) -> int:
        """History reserved for conditioning on observed lags."""
        return max(
            self.order[i] + self.season[i] * self.season[3] for i in (0, 2)
        )

    @property
    def intercept(self) -> bool:
        """Include a mean by default only for stationary specifications."""
        return self.loss == 0 if self.constant is None else self.constant

    def difference(self) -> Array:
        """Returns the product of ordinary and seasonal difference filters."""
        coefficients = np.ones(1)
        for period, count in (
            (1, self.order[1]),
            (self.season[3], self.season[1]),
        ):
            for _ in range(count):
                coefficients = np.pad(coefficients, (0, period)) - np.pad(
                    coefficients, (period, 0)
                )
        return coefficients

    def filters(self, raw: Array) -> tuple[Array, Array]:
        """Builds stationary AR and invertible MA polynomials."""
        ar, _, ma = self.order
        sar, _, _, period = self.season
        base_ar = raw[:ar]
        base_ma = raw[ar : ar + ma]
        season_ar = raw[ar + ma : ar + ma + sar]
        season_ma = raw[ar + ma + sar :]
        return (
            np.convolve(
                _polynomial(base_ar), _polynomial(season_ar, period or 1)
            ),
            np.convolve(
                _polynomial(base_ma), _polynomial(season_ma, period or 1)
            ),
        )


def _design(regressors: Array, spec: _Specification, size: int) -> Array:
    """Differences known features and scales from the training portion only."""
    if regressors.shape[1]:
        transformed = signal.lfilter(
            spec.difference(), [1.0], regressors, axis=0
        )[spec.loss :]
    else:
        transformed = regressors[spec.loss :]
    if spec.intercept:
        transformed = transformed - transformed[:size].mean(axis=0)
        transformed = np.column_stack((np.ones(len(transformed)), transformed))
    scale = np.max(np.abs(transformed[:size]), axis=0)
    return transformed[:, scale > 0] / scale[scale > 0]


def _fit(
    spec: _Specification, values: Array, design: Array, max_iter: int
) -> tuple[Array, Array, Array]:
    """Minimizes squared innovations conditional on the first observed lags."""
    count = sum(spec.order[::2]) + sum(spec.season[:3:2])
    inputs = design[: len(values)]
    initial = np.linalg.lstsq(inputs, values, rcond=None)[0]
    if not count:
        return np.ones(1), np.ones(1), design @ initial

    def residual(parameters: Array) -> Array:
        ar, ma = spec.filters(parameters[:count])
        noise = values - inputs @ parameters[count:]
        return signal.lfilter(ar, ma, noise)[spec.burn :]

    fitted = optimize.least_squares(
        residual,
        np.concatenate((np.zeros(count), initial)),
        max_nfev=max_iter,
        method="trf",
        bounds=(
            -np.r_[np.full(count, 3.0), np.full(len(initial), np.inf)],
            np.r_[np.full(count, 3.0), np.full(len(initial), np.inf)],
        ),
    )
    ar, ma = spec.filters(fitted.x[:count])
    return ar, ma, design @ fitted.x[count:]


@dataclasses.dataclass(frozen=True)
class _Conditional:
    """A forecast conditioned on history and its response to future shocks."""

    mean: Array
    innovations: Array
    ma: Array
    ar: Array
    difference: Array
    size: int


def _estimate(
    spec: _Specification, series: Array, known: Array, max_iter: int
) -> _Conditional:
    """Filters observed innovations and projects zero future shocks."""
    horizon = len(known) - len(series)
    if len(series) <= spec.loss + spec.burn + 1:
        raise ValueError("Insufficient history for the requested ARIMA orders.")
    difference = spec.difference()
    values = signal.lfilter(difference, [1.0], series)[spec.loss :]
    scale = np.max(np.abs(values)) or 1.0
    design = _design(known, spec, len(values))
    ar, ma, fitted = _fit(spec, values / scale, design, max_iter)
    innovations = signal.lfilter(ar, ma, values / scale - fitted[:-horizon])
    noise = signal.lfilter(ma, ar, np.pad(innovations, (0, horizon)))
    changes = (fitted[-horizon:] + noise[-horizon:]) * scale
    # Start integration at the last observed level, avoiding accumulated drift.
    if spec.loss:
        initial = signal.lfiltic([1.0], difference, series[-spec.loss :][::-1])
        changes, _ = signal.lfilter([1.0], difference, changes, zi=initial)
    return _Conditional(
        changes,
        innovations[spec.burn :] * scale,
        ma,
        ar,
        difference,
        sum(spec.order[::2]) + sum(spec.season[:3:2]) + design.shape[1],
    )


def _select(
    candidates: tuple[_Specification, ...],
    series: Array,
    known: Array,
    window: tuple[int, int, int],
    max_iter: int,
) -> _Specification:
    """Ranks candidates using no target values beyond the released prefix."""
    cut, start, stop = window
    prefix = series[:cut]
    scores = []
    for option in candidates:
        if len(prefix) <= option.loss + option.burn + 1:
            continue
        predicted = _estimate(option, prefix, known[:stop], max_iter).mean
        error = np.mean(np.abs(series[start:stop] - predicted[start - cut :]))
        scores.append((error, option))
    return min(scores, key=lambda pair: pair[0])[1]


def _compare(
    candidates: tuple[_Specification, ...],
    series: Array,
    known: Array,
    max_iter: int,
) -> _Conditional:
    """Fits every candidate once and returns the one with the lowest AICc.

    All error variances cover the same last observations. This makes models
    with different differences comparable. A candidate that needs over half
    of the history for its lags is left out.
    """
    first, *others = candidates
    states = [_estimate(first, series, known, max_iter)]
    for option in others:
        if 2 * (option.loss + option.burn) <= len(series):
            states.append(_estimate(option, series, known, max_iter))
    count = min(len(state.innovations) for state in states)
    scale = np.max(np.abs(series)) or 1.0

    def criterion(state: _Conditional) -> float:
        """Treats errors at the level of rounding as equal."""
        size = state.size + 1
        if count <= size + 1:
            return np.inf
        errors = state.innovations[-count:] / scale
        variance = max(np.mean(errors**2), np.finfo(float).eps ** 2)
        return count * (np.log(variance) + 2 * size / (count - size - 1))

    return min(states, key=criterion)


def _states(
    history: pd.DataFrame,
    panel: features.Panel,
    candidates: tuple[_Specification, ...],
    validation: int | None,
    max_iter: int,
) -> list[_Conditional]:
    """Selects and fits one model for each series at this origin."""
    groups = _local_windows.folds(
        history, panel, model="ARIMA", minimum=2, width=validation
    )

    def estimate(series, known):
        chosen = candidates
        if validation:
            window = next(groups)[0]
            chosen = (_select(candidates, series, known, window, max_iter),)
        return _compare(chosen, series, known, max_iter)

    return _per_series.each(panel, estimate, panel.targets, panel.known)


def _builder(
    candidates: tuple[_Specification, ...],
    validation: int | None,
    max_iter: int,
) -> Forecaster:
    """Builds a fresh set of per-series fits at each outer forecast origin."""
    max_iter = _validation.positive(max_iter, "max_iter")

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Chooses orders using only a tail of the available history."""
        panel = features.make_panel(history, future, freq, calendar=False)
        forecasts = [
            state.mean
            for state in _states(
                history, panel, candidates, validation, max_iter
            )
        ]
        panel.keys["prediction"] = np.asarray(forecasts).ravel()
        return panel.keys.sort_index()

    return forecast


def arima(
    order: Order = (1, 1, 0),
    *,
    seasonal_order: Season = (0, 0, 0, 0),
    constant: bool | None = None,
    max_iter: int = 100,
) -> Forecaster:
    """Fits a separate multiplicative seasonal ARIMA to each series.

    Args:
        order: Autoregressive order, difference count and moving average order.
        seasonal_order: Seasonal orders and period. Zero disables seasonality.
        constant: Include a mean in differenced space. Defaults to True only
            when both difference counts are zero.
        max_iter: Maximum residual evaluations in conditional least squares.

    Returns:
        A point forecaster using all supplied known covariates as regressors.
    """
    return _builder(_fixed(order, seasonal_order, constant), None, max_iter)


def _fixed(
    order: Order, seasonal_order: Season, constant: bool | None
) -> tuple[_Specification]:
    """Validates one specification for a fixed-order forecast."""
    order = _orders(order, (12, 2, 12))
    season = _orders(seasonal_order, (4, 2, 4, 1000000))
    if any(season[:3]) and season[3] < 2:
        raise ValueError("Seasonal terms require a period of at least two.")
    if constant is not None and not isinstance(constant, bool):
        raise ValueError("constant must be a boolean or None.")
    return (_Specification(order, season, constant),)


def auto_arima(
    *,
    period: int | None = None,
    validation: int | None = None,
    max_iter: int = 60,
) -> Forecaster:
    """Selects one ARIMA per series from a list of common orders.

    Args:
        period: Optional seasonal cycle of at least two observations.
        validation: None fits every candidate to the entire available history
            and takes the lowest AICc. A number takes the lowest absolute
            error on so many reserved observations among simpler candidates.
        max_iter: Evaluation budget per fit.

    Returns:
        A forecaster that selects each series independently. With a number for
        validation the winner is refitted on the entire available history. The
        validation fit excludes labels released at or after its origin
        and checks availability of every known input. For direct calls with
        regressors, use history.attrs['forecast_known_at'] for release times.
    """
    return _builder(*_search(period, validation), max_iter)


def _search(
    period: int | None, validation: int | None
) -> tuple[tuple[_Specification, ...], int | None]:
    """Builds the search shared by all automatic ARIMA forecasts."""
    if validation is not None:
        validation = _validation.positive(validation, "validation")
    if period is not None:
        period = _validation.positive(period, "period")
        if period < 2:
            raise ValueError("period must be at least two.")
    options = _COMPARED if validation is None else _VALIDATED
    return (
        tuple(
            _Specification(order, (*season, period or 0), constant)
            for order, season, constant in options
            if period or not any(season)
        ),
        validation,
    )
