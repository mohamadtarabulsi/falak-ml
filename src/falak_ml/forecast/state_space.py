# SPDX-License-Identifier: SUL-1.0
"""Fits Gaussian state-space models on released, regularly spaced histories."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import special

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _distributions
from falak_ml.forecast import _per_series
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _state_space_fit as fitting
from falak_ml.forecast import _validation

_Lags = int | abc.Sequence[int]


def _integer(value: int, name: str) -> int:
    """Validates nonnegative counts, including orders and random seeds."""
    if (
        isinstance(value, (bool, np.timedelta64))
        or not isinstance(value, (int, np.integer))
        or value < 0
    ):
        raise ValueError(f"{name} must be a nonnegative integer.")
    return int(value)


def _term(term: _Lags) -> fitting.Term:
    """Checks a highest lag, or sorts the lags of a list."""
    if not isinstance(term, (list, tuple, range)):
        return _integer(term, "order")
    lags = sorted(_validation.positive(lag, "Each chosen lag") for lag in term)
    if not lags or len(set(lags)) < len(lags):
        raise ValueError("List distinct lags, or pass 0 for none.")
    return tuple(lags)


def _orders(order: tuple, size: int, *, chosen: bool = False) -> tuple:
    """Checks each term. ARIMA terms p and q may be lists of chosen lags."""
    if not isinstance(order, tuple) or len(order) != size:
        raise ValueError(f"Expected an order tuple with {size} integers.")
    return tuple(
        _term(term) if chosen and place in (0, 2) else _integer(term, "order")
        for place, term in enumerate(order)
    )


def _integrated_errors(forecast: Any) -> np.ndarray:
    """Accumulates VARMAX forecast variance with cross-horizon covariance."""
    state = forecast.prediction_results
    design = state.design
    transition = state.transition
    # Cross holds Cov(current state, cumulative previous observations).
    cross = np.zeros_like(design.T)
    variance = np.zeros(design.shape[0])
    errors = []
    for index in range(len(forecast.predicted_mean)):
        covariance = state.predicted_state_cov[:, :, index]
        innovation = state.forecasts_error_cov[:, :, index]
        variance += np.diag(innovation) + 2 * np.diag(design @ cross)
        errors.append(np.sqrt(np.maximum(variance, 0)))
        cross = transition @ (cross + covariance @ design.T)
    return np.stack(errors)


@dataclasses.dataclass(frozen=True)
class _Output:
    """Selects conditional means, marginal quantiles or joint trajectories."""

    quantiles: tuple[float, ...] = ()
    samples: int = 0
    seed: int = 0

    def values(
        self,
        result: Any,
        horizon: int,
        known: np.ndarray | None,
        initial: np.ndarray | None,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Returns forecasts indexed by date, series and distribution label."""
        if self.samples:
            paths = result.simulate(
                nsimulations=horizon,
                anchor="end",
                exog=known,
                repetitions=self.samples,
                rng=rng,
            )
            if initial is not None:
                paths = initial[:, None] + np.cumsum(paths, axis=0)
            return paths
        forecast = result.get_forecast(steps=horizon, exog=known)
        mean = forecast.predicted_mean.reshape(horizon, -1)
        if initial is not None:
            mean = initial + np.cumsum(mean, axis=0)
        if not self.quantiles:
            return mean[:, :, None]
        errors = (
            _integrated_errors(forecast)
            if initial is not None
            else forecast.se_mean.reshape(mean.shape)
        )
        return mean[:, :, None] + errors[:, :, None] * special.ndtri(
            self.quantiles
        )


@dataclasses.dataclass(frozen=True)
class _StateSpace(ForecasterBase):
    """Stores configuration only. Every call fits from scratch."""

    order: tuple[fitting.Term, ...]
    trend: fitting.Trend
    covariates: bool
    maxiter: int
    seasonal: tuple[fitting.Term, ...] = ()
    difference: int = 0
    regression: bool = False
    output: _Output = _Output()

    def __post_init__(self) -> None:
        if not self.regression and not isinstance(self.trend, str):
            raise ValueError("trend must be n, c, t or ct.")
        fitting.degrees(self.trend)
        if not isinstance(self.covariates, bool):
            raise TypeError("covariates must be a boolean.")
        _validation.positive(self.maxiter, "maxiter")

    def _fit(self, target: np.ndarray, known: np.ndarray | None) -> Any:
        """Checks usable history and the rank of the regression inputs."""
        width = target.shape[1]
        if self.seasonal:
            lags = fitting.burn(self.order, self.seasonal)
        else:
            lags = max(self.order) * width
        columns = [] if known is None else [known]
        time = np.arange(1, len(target) + 1, dtype=float)
        columns.extend(time**power for power in fitting.degrees(self.trend))
        design = np.column_stack([target, *columns])
        if len(target) <= lags + design.shape[1] + 1:
            raise ValueError("Insufficient history for state-space orders.")
        if (np.ptp(target, axis=0) == 0).any() or (
            np.linalg.matrix_rank(design) < design.shape[1]
        ):
            raise _per_series.NoFitError(
                "Constant target or collinear model inputs."
            )
        return fitting.fit(
            target,
            known,
            order=self.order,
            seasonal=self.seasonal,
            trend=self.trend,
            regression=self.regression,
            maxiter=self.maxiter,
        )

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Preserves input order even when the grid is shuffled."""
        panel = features.make_panel(
            history, future, freq, calendar=False, use_known=self.covariates
        )
        size = len(panel.targets)
        if not self.seasonal and size < 2:
            raise ValueError("VARMAX needs at least two series.")
        if self.covariates:
            if not panel.known.shape[2]:
                raise ValueError("Supply at least one known covariate.")
            if not self.seasonal and not (panel.known == panel.known[0]).all():
                raise ValueError(
                    "VARMAX needs shared covariates across series."
                )
        rng = np.random.default_rng(self.output.seed)
        width = 1 if self.seasonal else size

        def forecast(index):
            """Fits the block of series that starts at one row."""
            target = panel.targets[index : index + width].T.copy()
            initial = None
            if self.difference:
                initial = target[-1].copy()
                target = np.diff(target, axis=0)
            train = test = None
            if self.covariates:
                known = panel.known[index, self.difference :]
                train = known[: len(target)].copy()
                test = known[len(target) :].copy()
            fit = self._fit(target, train)
            output = self.output.values(fit, panel.horizon, test, initial, rng)
            if not np.isfinite(output).all():
                raise ValueError("Non-finite state-space forecasts.")
            return output.transpose(1, 0, 2)

        predictions = (
            _per_series.each(panel, forecast, range(size))
            if self.seasonal
            else [forecast(0)]
        )
        values = np.concatenate(predictions).reshape(len(panel.keys), -1)
        rows = panel.keys.sort_index()
        if self.output.quantiles:
            rows = _distributions.expand(
                rows, "quantile", np.asarray(self.output.quantiles)
            )
        elif self.output.samples:
            rows = _distributions.expand(
                rows, "sample", np.arange(self.output.samples)
            )
        return rows.assign(
            prediction=values[np.argsort(panel.keys.index)].ravel()
        )


def sarimax(
    order: tuple[_Lags, int, _Lags] = (1, 0, 0),
    *,
    seasonal_order: tuple[_Lags, int, _Lags, int] = (0, 0, 0, 0),
    trend: str = "c",
    covariates: bool = False,
    maxiter: int = 100,
) -> _StateSpace:
    """Fits one maximum-likelihood SARIMAX model per series.

    Args:
        order: Autoregressive order, differences and moving-average order.
            Pass a list instead of an order to use only those lags, as in
            ([1, 12], 1, 0).
        seasonal_order: Seasonal terms followed by observations per cycle.
        trend: No trend (n), intercept (c), linear time (t), or both (ct).
        covariates: Regress on the supplied known features for each series.
        maxiter: Iteration limit of the optimizer. A search that stops early
            continues up to twice from the point that it reached.

    Returns:
        A point forecaster for the runner and state-space distribution helpers.
    """
    orders = _orders(order, 3, chosen=True)
    seasonal = _orders(seasonal_order, 4, chosen=True)
    if seasonal[3] == 1 or (seasonal[3] == 0 and any(seasonal[:3])):
        raise ValueError("Seasonal terms need a period of at least two.")
    return _StateSpace(orders, trend, covariates, maxiter, seasonal=seasonal)


def varmax(
    order: tuple[int, int] = (1, 0),
    *,
    difference: int = 0,
    trend: str = "c",
    covariates: bool = False,
    maxiter: int = 100,
    allow_mixed: bool = False,
) -> _StateSpace:
    """Fits all series jointly with an unrestricted innovation covariance.

    Args:
        order: VAR or VMA order (p, q). At least one must be positive.
        difference: Fit levels (0) or first differences (1). Return levels.
        trend: No trend (n), intercept (c), linear time (t), or both (ct).
        covariates: Include shared known regressors at each observation date.
        maxiter: Iteration limit of the optimizer. A search that stops early
            continues up to twice from the point that it reached.
        allow_mixed: Permit mixed VARMA with a backend identification warning.

    Returns:
        A point forecaster for the runner and state-space distribution helpers.
    """
    orders = _orders(order, 2)
    if not isinstance(allow_mixed, bool):
        raise TypeError("allow_mixed must be a boolean.")
    if not any(orders) or (all(orders) and not allow_mixed):
        raise ValueError("Choose either pure VAR (p, 0) or pure VMA (0, q).")
    difference = _integer(difference, "difference")
    if difference > 1:
        raise ValueError("difference must be zero or one.")
    return _StateSpace(
        orders, trend, covariates, maxiter, difference=difference
    )


def state_space_arima(
    order: tuple[_Lags, int, _Lags] = (1, 0, 0),
    *,
    seasonal_order: tuple[_Lags, int, _Lags, int] = (0, 0, 0, 0),
    trend: str | abc.Sequence[int] | None = None,
    covariates: bool = False,
    maxiter: int = 50,
) -> _StateSpace:
    """Fits local statsmodels ARIMA with trend terms in the regression.

    Args:
        order: Autoregressive order, differences and moving-average order.
            Pass a list instead of an order to use only those lags, as in
            ([1, 12], 1, 0).
        seasonal_order: Seasonal terms followed by observations per cycle.
        trend: n, c, t, ct or binary flags for successive powers of time
            from zero. Defaults to a constant unless differencing is used.
        covariates: Regress on the known features supplied for each series.
        maxiter: Iteration limit of the optimizer. A search that stops early
            continues up to twice from the point that it reached.

    Returns:
        A point forecaster for the runner and state-space distribution helpers.
    """
    model = sarimax(
        order,
        seasonal_order=seasonal_order,
        covariates=covariates,
        maxiter=maxiter,
    )
    terms = fitting.regression_trend(trend, model.order[1] + model.seasonal[1])
    return dataclasses.replace(model, regression=True, trend=terms)


def state_space_varima(
    order: tuple[int, int, int] = (1, 0, 0),
    *,
    trend: str | None = None,
    covariates: bool = False,
    maxiter: int = 50,
    allow_mixed: bool = False,
) -> _StateSpace:
    """Fits a joint VARMAX on levels or changes and forecasts levels.

    Args:
        order: Vector AR order, differences (0 or 1) and vector MA order.
        trend: n, c, t or ct in the fitted equation. Defaults to no trend.
        covariates: Include shared known inputs on the ending date of each
            change. The inputs stay on their original scale.
        maxiter: Iteration limit of the optimizer. A search that stops early
            continues up to twice from the point that it reached.
        allow_mixed: Permit mixed VARMA with a backend identification warning.

    Returns:
        A point forecaster for the runner and state-space distribution helpers.
    """
    ar, diff, ma = _orders(order, 3)
    return varmax(
        (ar, ma),
        difference=diff,
        trend="n" if trend is None else trend,
        covariates=covariates,
        maxiter=maxiter,
        allow_mixed=allow_mixed,
    )


def _point(model: _StateSpace) -> None:
    if not isinstance(model, _StateSpace) or model.output != _Output():
        raise TypeError("Supply a state-space point forecaster.")


def state_space_quantiles(
    model: _StateSpace,
    *,
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
) -> _StateSpace:
    """Returns marginal Gaussian quantiles conditional on fitted parameters."""
    _point(model)
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Supply quantiles.")
    return dataclasses.replace(model, output=_Output(quantiles=tuple(levels)))


def state_space_samples(
    model: _StateSpace,
    *,
    num_samples: int = 100,
    seed: int = 0,
) -> _StateSpace:
    """Simulates paths from the forecast origin through the entire horizon."""
    _point(model)
    count = _validation.positive(num_samples, "num_samples")
    output = _Output(samples=count, seed=_integer(seed, "seed"))
    return dataclasses.replace(model, output=output)
