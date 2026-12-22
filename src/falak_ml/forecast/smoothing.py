# SPDX-License-Identifier: SUL-1.0
"""Local innovations models fitted separately to each released series."""

from collections import abc
import itertools
import math

import numpy as np
import pandas as pd
from scipy import optimize

from falak_ml.forecast import _innovations
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation

_INVALID = 1e100


def _local(method: abc.Callable) -> abc.Callable:
    """Fits one local model per series and advances through any release gap."""

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Reestimates the model from the caller's training window only."""
        panel = features.target_panel(history, future, freq)
        panel.keys["prediction"] = np.asarray(
            [method(series, panel.horizon) for series in panel.targets]
        ).ravel()
        return panel.keys.sort_index()

    return forecast


def _fit(
    series: np.ndarray,
    horizon: int,
    candidates: abc.Iterable,
    warmup: int = 1,
    *,
    draw: abc.Callable | None = None,
) -> np.ndarray:
    """Compares conditional likelihoods with a small-sample penalty."""
    scale = max(abs(series.min()), abs(series.max())) or 1.0
    values = (series / scale).tolist()
    best, selected = math.inf, None
    skip = min(warmup, len(values) - 1)
    size = len(values) - skip
    for update, initial, bounds in candidates:
        # All models score exactly the same observations. Initialization is
        # deterministic. Include innovation variance in the parameter count.
        count = len(initial) + 1
        penalty = 2 * count * size / max(1, size - count - 1)

        def objective(params, *, rollout=update):
            """Rejects paths that overflow or cross a positive boundary."""
            try:
                loss, adjustment, _ = rollout(values, params.tolist(), 0, skip)
                score = size * math.log(max(loss / size, 1e-20)) + adjustment
            except (ArithmeticError, ValueError):
                return _INVALID
            return score if math.isfinite(score) else _INVALID

        result = optimize.minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 120},
        )
        for params in (np.asarray(initial), result.x):
            score = objective(params) + penalty
            if score >= min(best, _INVALID):
                continue
            try:
                _, _, future = update(values, params.tolist(), horizon)
            except (ArithmeticError, ValueError):
                continue
            if all(math.isfinite(value) for value in future):
                best = score
                selected = update, params.tolist(), future
    if selected is None:
        raise ValueError("No valid smoothing model for this series.")
    update, params, future = selected
    if draw is not None:
        # Only draw shocks once the winning structure and gains are fixed.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            _, _, future = update(values, params, horizon, skip, draw=draw)
    with np.errstate(over="ignore", invalid="ignore"):
        forecasts = np.asarray(future) * scale
    if not np.isfinite(forecasts).all():
        raise ValueError("Smoothing forecast outside the finite range.")
    return forecasts


def ets(
    code: str = "AAN", *, period: int = 1, damped: bool = False
) -> abc.Callable:
    """Fits an error, trend and seasonal innovations model.

    Args:
        code: Three characters. Error is A (additive) or M (multiplicative).
            Trend and season each also allow N (none).
        period: Cycle length for a seasonal model. Supply at least two cycles.
        damped: Whether to estimate a trend damping coefficient.

    Returns:
        A callable for predict, run and backtest.
    """
    return _local(_fixed_fit(code, period, damped))


def _fixed_fit(code: str, period: int, damped: bool) -> abc.Callable:
    """Validates a fixed ETS structure for point and path forecasts."""
    period = _validation.positive(period, "period")
    if (
        not isinstance(code, str)
        or len(code) != 3
        or code[0] not in "AM"
        or not set(code) <= set("NAM")
    ):
        raise ValueError("Invalid ETS code.")
    if code[2] != "N" and period == 1:
        raise ValueError("Seasonal ETS requires a period greater than one.")
    if not isinstance(damped, bool) or (damped and code[1] == "N"):
        raise ValueError("Only a trend can be damped.")
    candidate = _innovations.ets_candidate(code, period, damped)

    def fit(series, horizon, *, draw=None):
        """Checks data-dependent constraints before optimization."""
        if "M" in code and series.min() <= 0:
            raise ValueError("Multiplicative ETS needs positive observations.")
        if code[2] != "N" and len(series) < 2 * period:
            raise ValueError("Seasonal ETS needs two complete cycles.")
        return _fit(
            series,
            horizon,
            [candidate],
            period if code[2] != "N" else 1,
            draw=draw,
        )

    return fit


def auto_ets(*, period: int = 1) -> abc.Callable:
    """Selects the lowest penalized likelihood ETS structure per series."""
    return _local(_ets_fit(period))


def _ets_fit(period: int) -> abc.Callable:
    """Builds the shared automatic ETS fitter."""
    period = _validation.positive(period, "period")

    def fit(series, horizon, *, draw=None):
        """Uses multiplicative terms only for strictly positive observations."""
        terms = "AM" if series.min() > 0 else "A"
        seasonal = period > 1 and len(series) >= 2 * period
        choices = itertools.product(
            terms, "N" + terms, "N" + terms if seasonal else "N"
        )
        candidates = (
            _innovations.ets_candidate("".join(code), period, damping)
            for code in choices
            for damping in ([False, True] if code[1] != "N" else [False])
        )
        return _fit(
            series, horizon, candidates, period if seasonal else 1, draw=draw
        )

    return fit


def auto_ces(*, period: int = 1) -> abc.Callable:
    """Selects nonseasonal, simple, partial or full complex smoothing."""
    return _local(_ces_fit(period))


def _ces_fit(period: int) -> abc.Callable:
    """Builds the shared automatic complex smoothing fitter."""
    period = _validation.positive(period, "period")

    def fit(series, horizon, *, draw=None):
        """Only attempts seasonal states when two cycles are available."""
        kinds = ["none"]
        if period > 1 and len(series) >= 2 * period:
            kinds.extend(["simple", "partial", "full"])
        return _fit(
            series,
            horizon,
            (_innovations.complex_candidate(k, period) for k in kinds),
            period if len(kinds) > 1 else 1,
            draw=draw,
        )

    return fit
