# SPDX-License-Identifier: SUL-1.0
"""Multiple-seasonality exponential smoothing for regularly sampled series."""

from collections import abc
import dataclasses
import math
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _per_series
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast import harmonic_states as states

_TRENDS = ("none", "linear", "damped")
# Few frequencies suit a smooth cycle, many follow a sharp peak.
_LIMITS = (3, 10)


def _limits(max_harmonics):
    """Give the Fourier orders whose models are compared."""
    if max_harmonics is None:
        return _LIMITS
    return (_validation.positive(max_harmonics, "max_harmonics"),)


def _settings(periods, max_harmonics, trend):
    """Validate candidate cycles and return a deterministic search order."""
    if (
        not isinstance(periods, (abc.Sequence, np.ndarray))
        or isinstance(periods, str)
        or (isinstance(periods, np.ndarray) and periods.ndim != 1)
        or len(periods) == 0
        or any(
            not isinstance(p, numbers.Real)
            or isinstance(p, np.timedelta64)
            or not math.isfinite(p)
            or p < 2
            for p in periods
        )
    ):
        raise ValueError("periods must be a sequence of finite numbers >= 2.")
    cycles = tuple(sorted(map(float, periods)))
    if len(set(cycles)) != len(cycles):
        raise ValueError("periods must be distinct.")
    limits = _limits(max_harmonics)
    if not isinstance(trend, str) or trend not in (*_TRENDS, "auto"):
        raise ValueError("trend must be 'none', 'linear', 'damped' or 'auto'.")
    return cycles, limits, _TRENDS if trend == "auto" else (trend,)


def _frequencies(size, periods, limit):
    """Give the shortest period ownership of any shared harmonic."""
    unique = {}
    for period in periods:
        if size < 2 * period:
            continue
        for index in range(1, min(limit, int(period / 2)) + 1):
            frequency = index / period
            unique.setdefault(round(frequency, 12), (period, frequency))
    return tuple(unique.values())


def _bic(values, design):
    """Penalize harmonic pairs and discard ill-conditioned proposals."""
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=1e-10)
    if rank < design.shape[1]:
        return math.inf
    residuals = values - design @ coefficients
    mse = residuals @ residuals / len(values)
    return len(values) * math.log(max(1e-24, mse)) + rank * math.log(
        len(values)
    )


def _screen(values, periods, limit):
    """Forward-select distinct Fourier terms in the presence of a line."""
    time = np.arange(len(values))
    design = np.column_stack((np.ones(len(time)), time / len(time)))
    best = _bic(values, design)
    pool = {}
    for term in _frequencies(len(values), periods, limit):
        angle = math.tau * term[1] * time
        columns = [np.cos(angle)]
        if term[1] < 0.5:
            columns.append(np.sin(angle))
        pool[term] = np.column_stack(columns)
    selected = []
    while pool:
        winner = None
        for term, columns in pool.items():
            candidate = np.column_stack((design, columns))
            score = _bic(values, candidate)
            if score < best:
                winner, best = term, score
        if winner is None:
            break
        selected.append(winner)
        design = np.column_stack((design, pool.pop(winner)))
    return tuple(selected)


def _restore(values, center, scale):
    """Return forecasts in target units and check for numerical overflow."""
    with np.errstate(over="ignore"):
        restored = center + scale * values
    if not np.isfinite(restored).all():
        raise _per_series.NoFitError(
            "Harmonic forecast outside the finite number range."
        )
    restored.flags.writeable = False
    return restored


@dataclasses.dataclass(frozen=True, eq=False)
class HarmonicFit:
    """A fitted series and the model structure selected for it.

    Attributes:
        trend: Selected trend equation.
        terms: (Period, cycles per observation) pairs in selection order.
        alpha: Level innovation gain.
        beta: Slope innovation gain, zero without a trend.
        damping: Trend multiplier, one for an undamped model.
        gamma: Seasonal innovation gains aligned with terms.
        aicc: Corrected information criterion up to a shared constant.
        fitted: In-sample one-step predictions in the original units.
    """

    trend: str
    terms: states.Terms
    alpha: float
    beta: float
    damping: float
    gamma: tuple[float, ...]
    aicc: float
    fitted: np.ndarray = dataclasses.field(repr=False)
    _state: np.ndarray = dataclasses.field(repr=False)
    _transition: np.ndarray = dataclasses.field(repr=False)
    _row: np.ndarray = dataclasses.field(repr=False)
    _center: float = dataclasses.field(repr=False)
    _scale: float = dataclasses.field(repr=False)

    def predict(self, horizon: int) -> np.ndarray:
        """Project a positive number of steps with zero future innovations."""
        horizon = _validation.positive(horizon, "horizon")
        state = self._state
        values = np.empty(horizon)
        for index in range(horizon):
            values[index] = self._row @ state
            state = self._transition @ state
        return _restore(values, self._center, self._scale)


def _fit(values, periods, limits, trends):
    """Compare screened and nonseasonal models on the same observations."""
    if len(values) < 8:
        raise ValueError("Need at least eight released periods per series.")
    center = float(values.min() / 2 + values.max() / 2)
    scale = float(np.abs(values - center).max()) or 1.0
    scaled = (values - center) / scale
    subsets = dict.fromkeys(
        ((), *(_screen(scaled, periods, limit) for limit in limits))
    )
    candidates = []
    for trend in trends:
        for subset in subsets:
            model = states.Structure(trend, subset)
            solution = states.solve(scaled, model)
            if solution is not None:
                candidates.append(solution)
    chosen = min(candidates, key=lambda solution: solution.aicc)
    model = chosen.structure
    fitted, state = chosen.filter(scaled)
    transition, row, gains = model.matrices(chosen.params)
    offset = 1 if model.trend == "none" else 2
    return HarmonicFit(
        trend=model.trend,
        terms=model.terms,
        alpha=float(gains[0]),
        beta=0.0 if offset == 1 else float(gains[1]),
        damping=1.0 if offset == 1 else float(row[1]),
        gamma=model.seasonal_gains(chosen.params),
        aicc=chosen.aicc + 2 * len(values) * math.log(scale),
        fitted=_restore(fitted, center, scale),
        _state=state,
        _transition=transition,
        _row=row,
        _center=center,
        _scale=scale,
    )


def fit_harmonic(
    values: abc.Sequence[float] | np.ndarray,
    periods: abc.Sequence[float] = (7.0,),
    *,
    max_harmonics: int | None = None,
    trend: str = "auto",
) -> HarmonicFit:
    """Fit one complete, regularly spaced sequence of released observations.

    Args:
        values: At least eight real, finite observations in chronological order.
        periods: Candidate cycle lengths in observations, each at least two.
        max_harmonics: Largest Fourier order to try for each period. None
            tries 3 and 10 and keeps the model with the lower corrected AIC.
        trend: One of 'none', 'linear', 'damped', or 'auto' to compare all.

    Returns:
        The selected model, in-sample predictions and fitted parameters.
    """
    array = np.asarray(values)
    if (
        np.ma.is_masked(values)
        or array.ndim != 1
        or array.dtype.kind not in "iuf"
        or not np.isfinite(array).all()
    ):
        raise ValueError("values must be a finite real vector.")
    return _fit(array.astype(float), *_settings(periods, max_harmonics, trend))


def harmonic(
    periods: abc.Sequence[float] = (7.0,),
    *,
    max_harmonics: int | None = None,
    trend: str = "auto",
) -> Forecaster:
    """Build a local multiple-seasonality exponential smoothing model.

    Args:
        periods: Candidate cycle lengths in observations. Fractional lengths
            are allowed. Each cycle needs two complete repetitions.
        max_harmonics: Maximum Fourier order per cycle before selection. None
            tries 3 and 10 and keeps the better model for each series.
        trend: 'none', 'linear', 'damped' or 'auto' for per-series selection.

    Returns:
        A point forecaster for predict, backtest and run. Each series needs
        at least eight released observations at every origin.
    """
    settings = _settings(periods, max_harmonics, trend)

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Learn from released targets only and project through any gap."""
        panel = features.target_panel(history, future, freq)
        panel.keys["prediction"] = np.stack(
            _per_series.each(
                panel,
                lambda y: _fit(y, *settings).predict(panel.horizon),
                panel.targets,
            )
        ).ravel()
        return panel.keys.sort_index()

    return forecast
