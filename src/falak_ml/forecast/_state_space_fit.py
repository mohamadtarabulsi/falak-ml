# SPDX-License-Identifier: SUL-1.0
"""Validates deterministic terms and fits optional Gaussian likelihoods."""

from collections import abc
from typing import Any

import numpy as np

from falak_ml.forecast import _diagnostic_inputs
from falak_ml.forecast import _per_series

Trend = str | tuple[int, ...]
Term = int | tuple[int, ...]

_CONTINUATIONS = 2


def burn(order: tuple[Term, ...], seasonal: tuple[Term, ...]) -> int:
    """Counts the values that ARIMA differences and the largest lag use up."""
    ar, diff, ma, sar, sdiff, sma, period = (
        max(term) if isinstance(term, tuple) else term
        for term in (*order, *seasonal)
    )
    return diff + sdiff * period + max(ar + period * sar, ma + period * sma)


def degrees(trend: Trend) -> tuple[int, ...]:
    """Returns the powers of time used in a validated trend."""
    if isinstance(trend, str):
        if trend not in ("n", "c", "t", "ct"):
            raise ValueError("trend must be n, c, t or ct.")
        return tuple(i for i, code in enumerate("ct") if code in trend)
    return tuple(i for i, flag in enumerate(trend) if flag)


def regression_trend(
    trend: str | abc.Sequence[int] | None, differences: int
) -> Trend:
    """Converts ARIMA trend options to an immutable regression specification."""
    if trend is None:
        return "n" if differences else "c"
    if isinstance(trend, str):
        result: Trend = trend
    else:
        if (
            not isinstance(trend, abc.Sequence)
            or not trend
            or any(
                isinstance(flag, bool)
                or not isinstance(flag, (int, np.integer))
                or flag not in (0, 1)
                for flag in trend
            )
        ):
            raise ValueError("Supply a nonempty sequence of 0/1 trend flags.")
        result = tuple(trend) if any(trend) else "n"
    if any(power < differences for power in degrees(result)):
        raise ValueError("ARIMA trend degrees must be at least d + D.")
    return result


def optimize(
    search: abc.Callable[[np.ndarray | None, dict[str, Any]], Any],
    maxiter: int,
) -> Any:
    """Continues a search that stopped early from where it stopped.

    The optimizer estimates slopes from small steps. Close to the optimum their
    errors decide whether it finishes, so the same data could fit on one
    computer and fail on another. Smaller steps are more exact there.

    Args:
        search: Fits from the given or default parameters with these options.
        maxiter: Iteration limit of each search.

    Returns:
        The backend's result, which may still not have converged.
    """
    # The caller checks the result, so the backend need not warn as well.
    options: dict[str, Any] = {"maxiter": maxiter, "warn_convergence": False}
    # The backend adds entries to the options, so each search gets a copy.
    result = search(None, dict(options))
    for _ in range(_CONTINUATIONS):
        if (
            result.mle_retvals["converged"]
            or not np.isfinite(result.params).all()
        ):
            break
        result = search(result.params, {**options, "epsilon": 1e-7})
    return result


def _search(
    target: np.ndarray,
    known: np.ndarray | None,
    *,
    order: tuple[Term, ...],
    seasonal: tuple[Term, ...],
    trend: Trend,
    regression: bool,
    maxiter: int,
    **choices: Any,
) -> Any:
    """Maximizes the likelihood of one model specification."""
    options = dict(exog=known, order=order, trend=trend, **choices)
    if regression:
        module = _diagnostic_inputs.backend("statsmodels.tsa.arima.model")
        model = module.ARIMA(target, seasonal_order=seasonal, **options)
        return optimize(
            lambda start, method: model.fit(start, method_kwargs=method),
            maxiter,
        )
    if seasonal:
        module = _diagnostic_inputs.backend(
            "statsmodels.tsa.statespace.sarimax"
        )
        model = module.SARIMAX(target[:, 0], seasonal_order=seasonal, **options)
    else:
        module = _diagnostic_inputs.backend("statsmodels.tsa.statespace.varmax")
        model = module.VARMAX(target, **options)
    return optimize(
        lambda start, method: model.fit(start, disp=False, **method), maxiter
    )


def _chosen(search: abc.Callable[..., Any]) -> Any:
    """Fits an autoregression with single lags, which needs a second look.

    The backend keeps forecasts from growing without limit by a formula that
    holds only for lags without gaps. With gaps, its search can end at an
    explosive model whose likelihood means nothing. The second search starts
    from an unknown level, so its likelihood holds for every model.
    """
    try:
        result = search()
        if (
            result.mle_retvals["converged"]
            and (np.abs(result.arroots) >= 1).all()
        ):
            return result
    except np.linalg.LinAlgError:
        pass
    return search(enforce_stationarity=False)


def fit(
    target: np.ndarray,
    known: np.ndarray | None,
    *,
    order: tuple[Term, ...],
    seasonal: tuple[Term, ...],
    **settings: Any,
) -> Any:
    """Fits by maximum likelihood with deterministic backend initialization."""

    def search(**choices: Any) -> Any:
        options = {**settings, **choices}
        return _search(target, known, order=order, seasonal=seasonal, **options)

    if any(isinstance(terms[0], tuple) for terms in (order, seasonal) if terms):
        result = _chosen(search)
    else:
        result = search()
    if (
        not result.mle_retvals["converged"]
        or not np.isfinite(result.params).all()
    ):
        raise _per_series.NoFitError(
            "State-space fit did not converge. Try simpler orders, "
            "rescale the inputs or increase maxiter."
        )
    return result
