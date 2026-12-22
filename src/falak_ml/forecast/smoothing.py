# SPDX-License-Identifier: SUL-1.0
"""Local innovations models fitted separately to each released series."""

from collections import abc
import functools
import itertools
import math

import numpy as np
import pandas as pd
from scipy import optimize

from falak_ml.forecast import _innovations
from falak_ml.forecast import _per_series
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation

_INVALID = 1e100
# Four standard deviations of a relative error must fit above zero.
_WIDEST = 0.25

# Codes of the error, trend and season, each with whether the trend is damped.
_FORMS = {
    # Two forms for each of four kinds of series, with or without a trend and a
    # season, from https://arxiv.org/abs/2102.13209. The additive trends that
    # never flatten are added because hourly and yearly series often need them.
    "common": (
        ("ANN", False),
        ("MNN", False),
        ("AAN", False),
        ("AAN", True),
        ("MAN", False),
        ("MAN", True),
        ("ANA", False),
        ("MNM", False),
        ("AAA", False),
        ("AAA", True),
        ("MAM", True),
    ),
    "all": tuple(
        (error + trend + season, damped)
        for error, trend, season in itertools.product("AM", "NAM", "NAM")
        for damped in ((False, True) if trend != "N" else (False,))
    ),
}

# Settings that are newer than 0.6.0, with what models did before.
_ADDED = {
    "auto_ces": {"legacy": True},
    "auto_ces_samples": {"legacy": True},
    "auto_ets": {"forms": "all", "max_history": None, "legacy": True},
    "auto_ets_samples": {"forms": "all", "max_history": None, "legacy": True},
    "auto_theta": {"max_history": None, "legacy": True},
    "ets": {"legacy": True},
    "ets_samples": {"legacy": True},
    "fft": {"legacy": True},
    "four_theta": {"legacy": True},
    "select_four_theta": {"legacy": True},
    "tbats": {"engine": "tbats"},
    "theta_quantiles": {"max_history": None, "legacy": True},
    "theta_samples": {"max_history": None, "legacy": True},
}


def _local(method: abc.Callable) -> Forecaster:
    """Fits one local model per series and advances through any release gap."""

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Reestimates the model from the caller's training window only."""
        panel = features.target_panel(history, future, freq)
        panel.keys["prediction"] = np.asarray(
            _per_series.each(
                panel, lambda y: method(y, panel.horizon), panel.targets
            )
        ).ravel()
        return panel.keys.sort_index()

    return forecast


def _minimize(
    objective: abc.Callable, initial: list[float], bounds: list, simplex: bool
) -> np.ndarray:
    """Follows the slope, or moves a simplex where the slope misleads."""
    if simplex:
        # More steps would only fit the history a little better.
        limits = {"maxfev": 40 * len(initial), "xatol": 1e-3, "fatol": 1e-3}
    else:
        limits = {"maxiter": 120}
    return optimize.minimize(
        objective,
        initial,
        method="Nelder-Mead" if simplex else "L-BFGS-B",
        bounds=bounds,
        options=limits,
    ).x


def _search(
    values: list[float],
    horizon: int,
    candidates: abc.Iterable,
    skip: int,
    widest: float,
    simplex: bool = False,
) -> tuple | None:
    """Returns the rollout, coefficients and path with the best criterion.

    A model whose relative errors have a standard deviation above widest only
    wins if there is no other. A fourth item of a candidate, a function of its
    coefficients and the number of errors, adds to its criterion.
    """
    best, selected = (True, math.inf), None
    size = len(values) - skip
    for update, initial, bounds, *costs in candidates:
        # All models score exactly the same observations. Initialization is
        # deterministic. Include innovation variance in the parameter count.
        count = len(initial) + 1
        penalty = 2 * count * size / max(1, size - count - 1)

        def objective(params, *, rollout=update, extra=tuple(costs)):
            """Rejects paths that overflow or cross a positive boundary."""
            try:
                loss, adjustment, _ = rollout(values, params.tolist(), 0, skip)
                score = size * math.log(max(loss / size, 1e-20)) + adjustment
                score += sum(cost(params, size) for cost in extra)
            except (ArithmeticError, ValueError):
                return _INVALID
            return score if math.isfinite(score) else _INVALID

        found = _minimize(objective, initial, bounds, simplex)
        for params in (np.asarray(initial), found):
            score = objective(params) + penalty
            if score >= _INVALID:
                continue
            try:
                loss, adjustment, future = update(
                    values, params.tolist(), horizon, skip
                )
            except (ArithmeticError, ValueError):
                continue
            # Only relative errors come with an adjustment.
            wide = adjustment != 0 and loss > size * widest**2
            if (wide, score) < best and all(map(math.isfinite, future)):
                best = wide, score
                selected = update, params.tolist(), future
    return selected


def _slower(candidates: abc.Iterable) -> abc.Iterator[tuple]:
    """Repeats models of the first cycle with lower and lower first rates.

    The states of a multiplicative model must stay above zero. Without any
    change they are those of a cycle of positive values.
    """
    for update, initial, bounds, _ in candidates:
        lowest = [low for low, _ in bounds]
        for share in (1, 0.3, 0.1, 0.03, 0.01, 0):
            rates = np.maximum(share * np.asarray(initial), lowest)
            yield update, rates.tolist(), bounds


def _fit(
    series: np.ndarray,
    horizon: int,
    candidates: abc.Iterable,
    warmup: int = 1,
    *,
    draw: abc.Callable | None = None,
    average: bool = False,
    simplex: bool = False,
) -> np.ndarray:
    """Compares conditional likelihoods with a small-sample penalty.

    With average, candidates start from the averages of all cycles. If none of
    them fits, they start from the first cycle.
    """
    scale = max(abs(series.min()), abs(series.max())) or 1.0
    values = (series / scale).tolist()
    skip = min(warmup, len(values) - 1)
    if average:
        # Structures with the same trend and season share their start.
        start = functools.cache(
            functools.partial(_innovations.average_start, values, warmup)
        )
        candidates = tuple(candidates)
        averaged = (
            (functools.partial(update, start=start), *settings)
            for update, *settings in candidates
        )
        selected = _search(
            values, horizon, averaged, skip, _WIDEST, simplex
        ) or _search(values, horizon, _slower(candidates), skip, _WIDEST)
    else:
        plain = (candidate[:3] for candidate in candidates)
        selected = _search(values, horizon, plain, skip, math.inf)
    if selected is None:
        raise _per_series.NoFitError("No valid smoothing model.")
    update, params, future = selected
    if draw is not None:
        # Only draw shocks once the winning structure and gains are fixed.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            _, _, future = update(values, params, horizon, skip, draw=draw)
    with np.errstate(over="ignore", invalid="ignore"):
        forecasts = np.asarray(future) * scale
    if not np.isfinite(forecasts).all():
        raise _per_series.NoFitError(
            "Smoothing forecast outside the finite range."
        )
    return forecasts


def ets(
    code: str = "AAN",
    *,
    period: int = 1,
    damped: bool = False,
    legacy: bool = False,
) -> Forecaster:
    """Fits an error, trend and seasonal innovations model.

    Args:
        code: Three characters. Error is A (additive) or M (multiplicative).
            Trend and season each also allow N (none).
        period: Cycle length for a seasonal model. Supply at least two cycles.
        damped: Whether to estimate a trend damping coefficient.
        legacy: Whether to estimate as version 0.7.0 did, with the states of
            the first cycle and a trend that may change within a cycle, at any
            rate. Models saved by 0.7.0 open with True.

    Returns:
        A callable for predict, run and backtest.
    """
    return _local(_fixed_fit(code, period, damped, legacy))


def _fixed_fit(
    code: str, period: int, damped: bool, legacy: bool
) -> abc.Callable:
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
            average=not legacy,
        )

    return fit


def auto_ets(
    *,
    period: int = 1,
    forms: str = "common",
    max_history: int | None = None,
    legacy: bool = False,
) -> Forecaster:
    """Selects the lowest penalized likelihood ETS structure per series.

    Args:
        period: Cycle length. One disables seasonal structures.
        forms: "common" compares eleven structures that cover series with and
            without a trend or a season. "all" compares all 30, which takes
            two to five times as long and is rarely more accurate.
        max_history: Most periods to learn from, the latest ones of each
            series. The time grows with them, while old ones matter little.
        legacy: Whether to estimate each structure as version 0.7.0 did, see
            ets.

    Returns:
        A callable for predict, run and backtest.
    """
    return _local(_ets_fit(period, forms, max_history, legacy))


def upgrade(descriptor: dict) -> dict:
    """Adds the settings that models saved by 0.6.0 do not have yet.

    ETS and CES models started from the first cycle. Automatic ETS models
    compared all forms, and all models read all rows.
    Theta models left the ends of the history out of the season.
    Fourier models looked for a cycle only on grids with a step of one.
    TBATS models came from the tbats package.
    """
    name, parameters = descriptor["name"], descriptor["parameters"]
    if name == "local_fallback" and parameters["model"]["name"] != name:
        # Its settings hold the descriptor of the model that may fail.
        inner = upgrade(parameters["model"])
        return dict(descriptor, parameters=dict(parameters, model=inner))
    missing = _ADDED.get(str(name))
    if missing is None or not isinstance(parameters, dict):
        return descriptor
    return dict(descriptor, parameters=missing | parameters)


def _structures(forms: str, legacy: bool) -> list[tuple[str, bool]]:
    """Leaves out the common structure that version 0.7.0 did not compare."""
    skipped = ("MAN", False) if legacy and forms == "common" else None
    return [form for form in _FORMS[forms] if form != skipped]


def _ets_fit(
    period: int, forms: str, max_history: int | None, legacy: bool
) -> abc.Callable:
    """Builds the shared automatic ETS fitter."""
    period = _validation.positive(period, "period")
    if not isinstance(forms, str) or forms not in _FORMS:
        raise ValueError('forms must be "common" or "all".')
    if max_history is not None:
        max_history = _validation.positive(max_history, "max_history")

    def fit(series, horizon, *, draw=None):
        """Uses multiplicative terms only for strictly positive observations."""
        if max_history is not None:
            series = series[-max_history:]
        positive = series.min() > 0
        seasonal = period > 1 and len(series) >= 2 * period
        candidates = (
            _innovations.ets_candidate(code, period, damped)
            for code, damped in _structures(forms, legacy)
            if (positive or "M" not in code) and (seasonal or code[2] == "N")
        )
        return _fit(
            series,
            horizon,
            candidates,
            period if seasonal else 1,
            draw=draw,
            average=not legacy,
        )

    return fit


def auto_ces(*, period: int = 1, legacy: bool = False) -> Forecaster:
    """Selects nonseasonal, simple, partial or full complex smoothing.

    Args:
        period: Cycle length. One disables seasonal models.
        legacy: Whether to estimate as version 0.7.0 did, with the states of
            the first cycle and no limit on the trend. Models saved by 0.7.0
            open with True.

    Returns:
        A callable for predict, run and backtest.
    """
    return _local(_ces_fit(period, legacy))


def _ces_fit(period: int, legacy: bool) -> abc.Callable:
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
            average=not legacy,
            simplex=not legacy,
        )

    return fit
