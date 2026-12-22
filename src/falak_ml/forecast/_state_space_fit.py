# SPDX-License-Identifier: SUL-1.0
"""Validates deterministic terms and fits optional Gaussian likelihoods."""

from collections import abc
from typing import Any

import numpy as np

from falak_ml.forecast import _diagnostic_inputs

Trend = str | tuple[int, ...]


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


def fit(
    target: np.ndarray,
    known: np.ndarray | None,
    *,
    order: tuple[int, ...],
    seasonal: tuple[int, ...],
    trend: Trend,
    regression: bool,
    maxiter: int,
) -> Any:
    """Fits by maximum likelihood with deterministic backend initialization."""
    options = dict(exog=known, order=order, trend=trend)
    if regression:
        module = _diagnostic_inputs.backend("statsmodels.tsa.arima.model")
        model = module.ARIMA(target, seasonal_order=seasonal, **options)
        result = model.fit(method_kwargs={"maxiter": maxiter})
    else:
        if seasonal:
            module = _diagnostic_inputs.backend(
                "statsmodels.tsa.statespace.sarimax"
            )
            model = module.SARIMAX(
                target[:, 0], seasonal_order=seasonal, **options
            )
        else:
            module = _diagnostic_inputs.backend(
                "statsmodels.tsa.statespace.varmax"
            )
            model = module.VARMAX(target, **options)
        result = model.fit(maxiter=maxiter, disp=False)
    if (
        not result.mle_retvals["converged"]
        or not np.isfinite(result.params).all()
    ):
        raise ValueError(
            "State-space fit did not converge. Try simpler orders, "
            "rescale the inputs or increase maxiter."
        )
    return result
