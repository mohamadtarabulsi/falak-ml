# SPDX-License-Identifier: SUL-1.0
"""Decompose one released history or test a pair for lagged relationships."""

from collections import abc
import warnings

import numpy as np
from numpy import typing as npt
import pandas as pd

from falak_ml.forecast import _diagnostic_inputs as inputs
from falak_ml.forecast import _validation

Period = int | abc.Sequence[int]


def _cycles(period: Period, method: str, size: int) -> list[int]:
    """Prevents MSTL from silently dropping requested periods."""
    if isinstance(period, (tuple, list, range, np.ndarray)):
        if np.ndim(period) != 1 or len(period) == 0:
            raise ValueError("Expected a nonempty sequence of periods.")
        cycles = sorted(_validation.positive(p, "period") for p in period)
    else:
        cycles = [_validation.positive(period, "period")]
    if cycles[0] < 2 or len(set(cycles)) != len(cycles):
        raise ValueError("Periods must be distinct integers of at least two.")
    if method != "mstl" and len(cycles) != 1:
        raise ValueError("Use mstl to estimate more than one seasonal cycle.")
    if size < 2 * cycles[-1] + int(method == "mstl"):
        raise ValueError(
            "Need at least two complete cycles of the longest period "
            "and one additional observation for MSTL."
        )
    return cycles


def decompose(
    values: npt.ArrayLike,
    period: Period,
    *,
    method: str = "additive",
    robust: bool = False,
) -> pd.DataFrame:
    """Separates trend and seasonal effects in one regular history.

    Args:
        values: Vector or indexed Series, in observation order. Pass only
            released training values because smoothers use both directions.
        period: Observations per cycle or distinct periods for MSTL.
        method: "additive", "multiplicative", "stl" or "mstl".
        robust: Downweight outliers when fitting STL or MSTL.

    Returns:
        Observations, trend, combined seasonality, residual, detrended and
        seasonally adjusted history. MSTL also returns each seasonal effect.
    """
    if method not in ("additive", "multiplicative", "stl", "mstl"):
        raise ValueError("Unknown decomposition method.")
    if not isinstance(robust, bool) or (
        robust and method not in ("stl", "mstl")
    ):
        raise ValueError("robust must be a boolean and requires STL or MSTL.")
    observed = inputs.series(values, varying=False)
    cycles = _cycles(period, method, len(observed))
    data = observed.to_numpy()
    backend = inputs.backend("statsmodels.tsa.seasonal")
    product = method == "multiplicative"
    if product and (data <= 0).any():
        raise ValueError("Multiplicative decomposition needs positive values.")
    if method == "mstl":
        fit = backend.MSTL(
            data, periods=cycles, stl_kwargs={"robust": robust}
        ).fit()
    elif method == "stl":
        fit = backend.STL(data, period=cycles[0], robust=robust).fit()
    else:
        fit = backend.seasonal_decompose(
            data, model=method, period=cycles[0], extrapolate_trend="period"
        )
    components = np.asarray(fit.seasonal).reshape(len(data), len(cycles))
    seasonal = components.sum(axis=1)
    trend = np.asarray(fit.trend)
    if product and ((trend <= 0).any() or (seasonal <= 0).any()):
        raise ValueError("Multiplicative trend and factors must stay positive.")
    remove = np.divide if product else np.subtract
    result = pd.DataFrame(
        {
            "observed": data,
            "trend": trend,
            "seasonal": seasonal,
            "residual": np.asarray(fit.resid),
            "detrended": remove(data, trend),
            "deseasonalized": remove(data, seasonal),
        },
        index=observed.index,
    )
    if method == "mstl":
        for cycle, effect in zip(cycles, components.T):
            result[f"seasonal_{cycle}"] = effect
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Decomposition produced nonfinite components.")
    return result


def detrend(
    values: npt.ArrayLike,
    period: Period,
    *,
    method: str = "additive",
    robust: bool = False,
) -> pd.Series:
    """Removes the fitted trend by subtraction or multiplicative division."""
    parts = decompose(values, period, method=method, robust=robust)
    return parts["detrended"]


def deseasonalize(
    values: npt.ArrayLike,
    period: Period,
    *,
    method: str = "additive",
    robust: bool = False,
) -> pd.Series:
    """Removes all seasonal effects, retaining the fitted trend and noise."""
    parts = decompose(values, period, method=method, robust=robust)
    return parts["deseasonalized"]


def stationarity(
    values: npt.ArrayLike,
    *,
    regression: str = "c",
    max_lag: int | None = None,
) -> pd.DataFrame:
    """Runs augmented Dickey-Fuller and KPSS tests side by side.

    Args:
        values: A released series in observation order.
        regression: "c" for a constant or "ct" to include a linear trend.
        max_lag: Upper bound for ADF lag selection by AIC, including zero.
            KPSS selects its own bandwidth.

    Returns:
        One row per test with the null hypothesis, statistic, p-value,
        relation to any p-value bound, lag count and critical values.
    """
    if regression not in ("c", "ct"):
        raise ValueError("regression must be 'c' or 'ct'.")
    data = inputs.series(values).to_numpy()
    if len(data) < 8 or not np.ptp(np.diff(data)):
        raise ValueError("Need at least eight values with varying increments.")
    if max_lag is not None:
        if (
            not isinstance(max_lag, (int, np.integer))
            or isinstance(max_lag, (bool, np.timedelta64))
            or max_lag < 0
            or max_lag > len(data) // 2 - len(regression) - 1
        ):
            raise ValueError("Invalid max_lag for this series.")
    stats = inputs.backend("statsmodels.tsa.stattools")
    exceptions = inputs.backend("statsmodels.tools.sm_exceptions")
    adf = stats.adfuller(
        data, maxlag=max_lag, regression=regression, result_object=True
    )
    # KPSS tabulates only selected tail probabilities. Preserve censoring
    # explicitly in the returned table, even when warnings are errors.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", exceptions.InterpolationWarning)
        kpss = stats.kpss(data, regression=regression, result_object=True)
    relation = "="
    if kpss.statistic > kpss.critical_values["1%"]:
        relation = "<"
    elif kpss.statistic < kpss.critical_values["10%"]:
        relation = ">"
    null = "level stationary" if regression == "c" else "trend stationary"
    rows = []
    for test, result, hypothesis, bound in (
        ("ADF", adf, "unit root", "="),
        ("KPSS", kpss, null, relation),
    ):
        if not np.isfinite([result.statistic, result.pvalue]).all():
            raise ValueError(f"Undefined {test} statistic for this series.")
        rows.append(
            {
                "test": test,
                "null": hypothesis,
                "statistic": result.statistic,
                "p_relation": bound,
                "p_value": result.pvalue,
                "lags": result.lags,
                "critical_1pct": result.critical_values["1%"],
                "critical_5pct": result.critical_values["5%"],
                "critical_10pct": result.critical_values["10%"],
            }
        )
    return pd.DataFrame(rows).set_index("test")


def granger(
    target: npt.ArrayLike, predictor: npt.ArrayLike, *, max_lag: int = 1
) -> pd.DataFrame:
    """Tests whether predictor lags improve a linear model of the target.

    Args:
        target: Released response in time order.
        predictor: Candidate driver on the identical time grid.
        max_lag: Test orders one through this lag, each with an intercept.

    Returns:
        F statistics, raw and Holm-adjusted p-values and degrees of freedom.
        Each order tests all predictor lags jointly against target lags alone.
    """
    order = _validation.positive(max_lag, "max_lag")
    data = inputs.pair(target, predictor)
    if len(data) <= 3 * order + 1:
        raise ValueError("Insufficient observations for this max_lag.")
    # Perfect collinearity can silently invalidate the joint F statistic.
    lagged = np.lib.stride_tricks.sliding_window_view(data[:-1], order, axis=0)
    design = lagged.reshape(len(data) - order, 2 * order)
    design = np.column_stack((np.ones(len(design)), design))
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("The lagged regression is rank deficient.")
    stats = inputs.backend("statsmodels.tsa.stattools")
    exceptions = inputs.backend("statsmodels.tools.sm_exceptions")
    multiple = inputs.backend("statsmodels.stats.multitest")
    try:
        tests = stats.grangercausalitytests(data, maxlag=order)
    except exceptions.InfeasibleTestError as exc:
        raise ValueError("Granger test is undefined for these series.") from exc
    rows = [tests[lag][0]["ssr_ftest"] for lag in range(1, order + 1)]
    result = pd.DataFrame(
        rows,
        index=pd.RangeIndex(1, order + 1, name="lag"),
        columns=["f_statistic", "p_value", "df_den", "df_num"],
    )
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Nonfinite Granger statistic.")
    result["p_holm"] = multiple.multipletests(
        result["p_value"].to_numpy(), method="holm"
    )[1]
    return result
