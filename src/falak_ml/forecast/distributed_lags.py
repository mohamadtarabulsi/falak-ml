# SPDX-License-Identifier: SUL-1.0
"""Dask boosting with the same seasonal and streaming lags as lag_regression."""

from collections import abc
import dataclasses
from typing import Any

from falak_ml.forecast.pooled import _Pooled, distributed_model
from falak_ml.forecast.pooled_lags import lag_regression


def distributed_lag_model(
    client: Any,
    *,
    estimator: Any = None,
    partitions: int | None = None,
    mix_rows: bool = False,
    scale: bool = False,
    log1p: bool = False,
    differences: int | abc.Sequence[int] = (),
    strategy: str = "recursive",
    lags: abc.Sequence[int] = (1, 2, 7),
    rolling: abc.Sequence[int] = (),
    seasonal: abc.Sequence[tuple[int, int]] = (),
    expanding: bool = False,
    ewm: float | None = None,
    statistics: abc.Sequence[str] | None = None,
    quantiles: abc.Sequence[float] | None = None,
    offset: int = 1,
    calendar: bool = True,
) -> _Pooled:
    """Build a Dask forecaster with bounded state for each series.

    Args:
        client: Synchronous Dask client used for fitting and prediction.
        estimator: Dask booster or forest template as in distributed_model.
        partitions: Number of series blocks, defaulting to the worker count.
        mix_rows: Redistribute rows after calculating lags and release masks.
        scale: Standardize transformed targets per series before building lags.
        log1p: Apply log(1+y) before differencing.
        differences: Positive lag or ordered lags for fixed differencing.
        strategy: Recursive rollout or a direct estimator per fitted lead.
        lags: Individual lags in periods.
        rolling: Trailing window lengths of at least two periods.
        seasonal: Pairs of season length and number of seasons.
        expanding: Include statistics over the available history.
        ewm: Exponential weight in (0, 1], seeded with the first observation.
        statistics: Mean, sample std, sum, min or max in lowercase.
        quantiles: Exact quantile levels for fixed windows only.
        offset: Distance to the newest observation in a summary, measured
            in seasons for seasonal summaries and periods otherwise.
        calendar: Include cyclical calendar features and a weekend flag.

    Returns:
        A configuration accepted by the distributed fit, preparation and
        validation functions. See lag_regression for statistic defaults.

    Raises:
        ValueError: For unsupported strategies, transforms or lag settings.
        TypeError: For invalid calendar or scale flags.
    """
    base = distributed_model(
        client,
        estimator=estimator,
        partitions=partitions,
        mix_rows=mix_rows,
        scale=scale,
        log1p=log1p,
        differences=differences,
        strategy=strategy,
        calendar=calendar,
    )
    model = lag_regression(
        lags=lags,
        rolling=rolling,
        seasonal=seasonal,
        expanding=expanding,
        ewm=ewm,
        statistics=statistics,
        quantiles=quantiles,
        offset=offset,
    )
    return dataclasses.replace(base, spec=model.spec)
