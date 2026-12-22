# SPDX-License-Identifier: SUL-1.0
"""Standard, optimized and dynamic Theta models of Fiorucci et al. (2016)."""

from collections import abc
import dataclasses
import numbers

import numpy as np
from numpy import typing as npt
from scipy import optimize, signal, special

from falak_ml.forecast._types import Forecaster
from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast._sample_panel import Sampling
from falak_ml.forecast.smoothing import _local

_MODELS = ("STM", "DSTM", "OTM", "DOTM")


def _check(period, model, decomposition, seasonality, max_history):
    """Validates settings before the first forecast origin."""
    period = _validation.positive(period, "period")
    if model is not None and model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS} or None")
    if decomposition not in ("additive", "multiplicative"):
        raise ValueError("Expected additive or multiplicative decomposition")
    if seasonality is not None and not isinstance(seasonality, bool):
        raise ValueError("seasonality must be a bool or None")
    if period == 1 and seasonality:
        raise ValueError("Forced seasonality requires period >= 2")
    if max_history is not None:
        max_history = _validation.positive(max_history, "max_history")
        if max_history < 4:
            raise ValueError("max_history must be at least 4")
    return period, max_history


def _significant(values, period):
    """Checks lag-period autocorrelation against a Bartlett approximation."""
    centered = values - np.mean(values)
    products = signal.correlate(centered, centered)[len(values) - 1 :]
    acf = products[1 : period + 1] / products[0]
    tolerance = np.sqrt((1 + 2 * np.sum(acf[:-1] ** 2)) / len(values))
    return acf[-1] > special.ndtri(0.95) * tolerance


def _adjust(values, period, decomposition, seasonality):
    """Removes a centered moving-average seasonal profile if requested."""
    if seasonality and len(values) < 2 * period:
        raise ValueError("Forced seasonality needs at least two cycles")
    if (
        period == 1
        or seasonality is False
        or len(values) < 2 * period
        or np.ptp(values) == 0
        or (seasonality is None and not _significant(values, period))
    ):
        return values, np.zeros(1), False

    weights = np.ones(period) / period
    if period % 2 == 0:
        weights = np.convolve(weights, [0.5, 0.5])
    trend = signal.convolve(values, weights, mode="valid")
    index = np.arange(len(values))
    middle = index[period // 2 : -(period // 2)]
    multiplicative = (
        decomposition == "multiplicative"
        and values.min() > 0
        and trend.min() > 0
    )
    deviations = (
        values[middle] / trend if multiplicative else values[middle] - trend
    )
    phase = middle % period
    effect = np.bincount(phase, deviations) / np.bincount(phase)
    if multiplicative:
        effect /= effect.mean()
        return values / effect[index % period], effect, True
    effect -= effect.mean()
    return values - effect[index % period], effect, False


def _lines(values):
    """Computes each prefix OLS line on one-based observation indices."""
    time = np.arange(1, len(values) + 1, dtype=float)
    total = np.cumsum(values)
    mean = total / time
    centered = np.cumsum(time * values) - total * (time + 1) / 2
    slope = 12 * centered[1:] / (time[1:] * (time[1:] ** 2 - 1))
    return time[1:], mean[1:] - slope * (time[1:] + 1) / 2, slope


def _estimate(values, lines, model):
    """Profiles initial level and trend weight out of conditional MSE."""
    time, intercept, slope = lines
    if not model.startswith("D"):
        intercept, slope = intercept[-1], slope[-1]

    def profile(alpha):
        """Fits a constrained two-column regression given SES smoothing."""
        decay = 1 - alpha
        levels = signal.lfilter([alpha], [1, -decay], values)[1:]
        # Parameterize the initial state by its contribution after two
        # updates to avoid division by a tiny (1 - alpha) ** 2.
        loading = decay ** (time - 2)
        trend = (
            loading * decay**2 * intercept
            + (1 - loading * decay**3) * slope / alpha
        )
        initial = loading[:-1]
        residual = values[2:] - levels[:-1]
        length = initial @ initial
        weight = 0.5
        if model.endswith("OTM"):
            orthogonal = trend[:-1] - initial * (
                (initial @ trend[:-1]) / length
            )
            norm = orthogonal @ orthogonal
            if norm > 1e-28:
                target = residual - initial * ((initial @ residual) / length)
                weight = np.clip((orthogonal @ target) / norm, 0, 1 - 1e-7)
        residual -= weight * trend[:-1]
        start = (initial @ residual) / length
        residual -= start * initial
        level = levels[-1] + loading[-1] * start
        return np.mean(residual**2), alpha, 1 / (1 - weight), level, start

    grid = np.linspace(0.0001, 0.9999, 17)
    trial = [profile(alpha) for alpha in grid]
    best = min(range(len(grid)), key=lambda i: trial[i][0])
    bounds = (grid[max(0, best - 1)], grid[min(best + 1, len(grid) - 1)])
    result = optimize.minimize_scalar(
        lambda alpha: profile(alpha)[0], bounds=bounds, method="bounded"
    )
    return min(trial[best], profile(result.x))


@dataclasses.dataclass(frozen=True)
class ThetaFit:
    """A fitted univariate model with states on the deseasonalized scale.

    MSE excludes the first two observations. The seasonal profile starts
    at the first training sample. An inactive profile is a single zero.
    """

    model: str
    alpha: float
    theta: float
    mse: float
    level: float
    mean: float
    slope: float
    n: int
    seasonal: tuple[float, ...]
    multiplicative: bool
    initial_level: float

    def _roll(self, horizon, uncertainty, shocks=None):
        """Advances from the released state with optional observation shocks."""
        horizon = _validation.positive(horizon, "horizon")
        point = np.empty(horizon) if shocks is None else np.empty_like(shocks)
        std = np.empty(horizon)
        level, mean, slope = self.level, self.mean, self.slope
        decay = 1 - self.alpha
        weight = 1 - 1 / self.theta
        covariance = np.zeros((3, 3))
        dynamic = self.model.startswith("D")
        for step in range(horizon):
            time = self.n + step
            power = decay**time
            intercept = mean - (time + 1) * slope / 2
            gain = (1 - power * decay) / self.alpha
            value = level + weight * (power * intercept + slope * gain)
            if shocks is not None:
                value = value + shocks[step]
            point[step] = value
            level += self.alpha * (value - level)
            if not dynamic:
                # Keep the regression line fixed as its midpoint advances.
                mean += slope / 2
                std[step] = np.sqrt(1 + step * self.alpha**2)
                continue

            count = time + 1
            delta = value - mean
            mean += delta / count
            loading = 6 / (count * (count + 1))
            shrink = (count - 2) / (count + 1)
            slope = shrink * slope + loading * delta
            if uncertainty:
                # The dynamic OLS update is linear in the random states
                # (level, mean, slope) once the sample count is fixed.
                gradient = np.array(
                    [1, weight * power, weight * (gain - power * count / 2)]
                )
                std[step] = np.sqrt(1 + gradient @ covariance @ gradient)
                update = np.array([self.alpha, 1 / count, loading])
                base = np.array(
                    [[decay, 0, 0], [0, time / count, 0], [0, -loading, shrink]]
                )
                transition = base + np.outer(update, gradient)
                covariance = transition @ covariance @ transition.T + np.outer(
                    update, update
                )

        phase = (self.n + np.arange(horizon)) % len(self.seasonal)
        effect = np.asarray(self.seasonal)[phase]
        if shocks is not None:
            effect = effect[:, None]
        if self.multiplicative:
            return point * effect, std * effect if uncertainty else None
        return point + effect, std

    def predict(self, horizon: int) -> np.ndarray:
        """Forecasts the next horizon observations in the original units."""
        return self._roll(horizon, False)[0]

    def sample(
        self, horizon: int, *, num_samples: int = 500, seed: int = 0
    ) -> np.ndarray:
        """Draws conditional Gaussian paths shaped (horizon, num_samples).

        Each innovation affects the level and, for dynamic Theta models,
        the fitted line used to forecast subsequent steps on that path.
        """
        horizon = _validation.positive(horizon, "horizon")
        spec = Sampling.create(num_samples, None, seed)
        shocks = np.random.default_rng(spec.seed).normal(
            scale=np.sqrt(self.mse), size=(horizon, spec.count)
        )
        return self._roll(horizon, False, shocks)[0]

    def covariance(self, horizon: int) -> np.ndarray:
        """Returns the conditional covariance between all pairs of leads.

        Use for short horizons where the full square matrix fits in memory.
        Each column of the response is the effect of one unit innovation.
        """
        horizon = _validation.positive(horizon, "horizon")
        # Propagate deviations directly to avoid cancellation on large series.
        centered = dataclasses.replace(
            self,
            mean=0.0,
            slope=0.0,
            level=0.0,
            seasonal=self.seasonal if self.multiplicative else (0.0,),
        )
        response = ThetaFit._roll(centered, horizon, False, np.eye(horizon))[0]
        return self.mse * (response @ response.T)

    def quantiles(
        self,
        horizon: int,
        *,
        quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
    ) -> np.ndarray:
        """Returns Gaussian marginal quantiles shaped (horizon, levels)."""
        levels = _validation.levels(quantiles)
        if levels is None:
            raise ValueError("Expected quantiles.")
        point, std = self._roll(horizon, True)
        scale = std * np.sqrt(self.mse)
        return point[:, None] + scale[:, None] * special.ndtri(levels)

    def interval(
        self, horizon: int, *, coverage: float = 0.9
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns pointwise Gaussian bounds given fitted parameters."""
        if not isinstance(coverage, numbers.Real) or not 0 < coverage < 1:
            raise ValueError("coverage must be strictly between zero and one")
        point, std = self._roll(horizon, True)
        radius = -special.ndtri((1 - coverage) / 2) * np.sqrt(self.mse) * std
        return point - radius, point + radius


def fit_theta(
    values: npt.ArrayLike,
    *,
    period: int = 1,
    model: str | None = None,
    decomposition: str = "multiplicative",
    seasonality: bool | None = None,
    max_history: int | None = None,
) -> ThetaFit:
    """Fits a Theta model to one regularly sampled released history.

    Args:
        values: Finite univariate history with at least four observations.
        period: Samples per seasonal cycle. One disables seasonality.
        model: STM, DSTM, OTM, DOTM or None for automatic selection.
        decomposition: Additive or multiplicative seasonal adjustment. For
            nonpositive data, multiplicative falls back to additive.
        seasonality: Force, disable or automatically test seasonal adjustment.
        max_history: Most observations to learn from, the latest ones.

    Returns:
        Fitted parameters and forecasts for the smallest conditional MSE.
    """
    period, max_history = _check(
        period, model, decomposition, seasonality, max_history
    )
    shape = np.shape(values)
    if len(shape) != 1 or shape[0] < 4:
        raise ValueError("Expected a univariate history of length >= 4")
    values = _arrays.numeric(values, shape)
    if max_history is not None:
        values = values[-max_history:]
    scale = float(np.max(np.abs(values))) or 1.0
    adjusted, effect, multiply = _adjust(
        values / scale, period, decomposition, seasonality
    )
    lines = _lines(adjusted)
    if np.ptp(adjusted) == 0:
        loss, alpha, theta, level = 0.0, 0.5, 2.0, adjusted[0]
        initial, slope = level / 2, 0.0
        level *= 1 - 0.5 ** (len(adjusted) + 1)
        selected = model or "STM"
    else:
        candidates = (model,) if model else _MODELS
        estimates = {key: _estimate(adjusted, lines, key) for key in candidates}
        selected = min(candidates, key=lambda key: estimates[key][0])
        loss, alpha, theta, level, start = estimates[selected]
        initial, slope = start / (1 - alpha) ** 2, lines[2][-1]
    if not multiply:
        effect *= scale
    return ThetaFit(
        model=selected,
        alpha=float(alpha),
        theta=float(theta),
        mse=float(loss) * scale * scale,
        level=float(level) * scale,
        mean=float(adjusted.mean()) * scale,
        slope=float(slope) * scale,
        n=len(adjusted),
        seasonal=tuple(effect.tolist()),
        multiplicative=multiply,
        initial_level=float(initial) * scale,
    )


def auto_theta(
    *,
    period: int = 1,
    model: str | None = None,
    decomposition: str = "multiplicative",
    seasonality: bool | None = None,
    max_history: int | None = None,
) -> Forecaster:
    """Fits Theta per series at each origin in predict, run or backtest.

    The arguments follow fit_theta. Leave model unset to compare all four
    variants using each series' released observations.
    """
    period, max_history = _check(
        period, model, decomposition, seasonality, max_history
    )

    def forecast(series, horizon):
        """Selects and fits from this window alone."""
        return fit_theta(
            series,
            period=period,
            model=model,
            decomposition=decomposition,
            seasonality=seasonality,
            max_history=max_history,
        ).predict(horizon)

    return _local(forecast)
