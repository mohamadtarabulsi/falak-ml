# SPDX-License-Identifier: SUL-1.0
"""Fit panel regressions on Polars data for the next horizon."""

from __future__ import annotations

from collections import abc
from typing import Any

from falak_ml.forecast import (
    _polars_starts,
    lag_transforms as lt,
    polars_design,
    polars_group,
    polars_input,
    polars_options,
)
from falak_ml.forecast.polars_fitted import PolarsFitted


def fit_polars(
    data: polars_input.Source,
    models: polars_options.Models | None = None,
    *,
    horizon: int | abc.Sequence[int],
    max_history: int | None = None,
    keep_last_n: int | None = None,
    freq: str | int = "D",
    known: abc.Sequence[str] = (),
    date_features: abc.Sequence[str] = (),
    date_encoding: str = "raw",
    date_timezone: str = "UTC",
    known_by_horizon: abc.Mapping[int, abc.Sequence[str]] | None = None,
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    strategy: str = "direct",
    lags: abc.Sequence[int] = (1, 7),
    lag_transforms: lt.Requests | None = None,
    group_lag_transforms: polars_group.Requests | None = None,
    groupby: abc.Sequence[str] = (),
    time_agg: str | None = "sum",
    expanding: bool = False,
    ewm: float | None = None,
    rolling: abc.Sequence[int] = (),
    seasonal: abc.Sequence[tuple[int, int]] = (),
    statistics: abc.Sequence[str] | None = None,
    quantiles: abc.Sequence[float] | None = None,
    offset: int = 1,
    differences: int | abc.Sequence[int] | str = (),
    log1p: bool = False,
    scale: str | bool = False,
    boxcox: bool = False,
    season_length: int | None = None,
    global_transformer: Any = None,
    target_transforms: abc.Sequence[Any] | None = None,
    freeze_scale: bool = False,
    sample_weight: str | None = None,
    fitted: bool = False,
    fit_kwargs: polars_options.FitOptions | None = None,
    short: str = "raise",
) -> PolarsFitted:
    """Fit panel regressions for the next horizon without a backtest.

    Args:
        data: Polars or pandas table, LazyFrame or path of a CSV or Parquet
            file with ds, y and optional unique_id, available_at and future
            covariate rows with null y.
        models: Named scikit-learn regressors. Defaults to ridge regression.
        horizon: Number of target periods or increasing one-based leads
            such as [1, 7]. Recursive strategies compute intermediate steps.
        max_history: Restrict training and feature history to this many
            periods before the origin, including unpublished periods.
        keep_last_n: Cap retained history and fitted target dates per ID
            after training. Requires enough raw rows for every finite lag
            and difference. Freeze adaptive scales or set max_history.
        freq: UTC calendar such as D, 15min, B or ME, or a positive integer
            stride for integer ds, available_at and known_at.
        known: Numeric features with known_at strictly before the origin.
        date_features: Calendar fields of the target timestamp, such as
            weekday, hour, is_month_end or days_in_month.
        date_encoding: Raw, continuous, cyclic or one_hot calendar values.
        date_timezone: Local clock for date features, default UTC.
        known_by_horizon: Subsets of known by lead, direct or stacked only.
            Unlisted leads retain every known feature.
        past: Numeric inputs from the preceding observation, released
            alongside y. Held fixed throughout the forecast horizon.
        static: Numeric inputs constant within each series.
        strategy: Fit per lead ("direct"), one estimator with lead as a
            feature ("stacked") or one with feedback ("recursive").
        lags: Point lags in periods at issuance.
        lag_transforms: Map ages to lag_transforms expressions in periods.
        group_lag_transforms: A mapping for one pool or LagGroup plans
            with groupby labels and a time_agg reduction for each pool.
        groupby: Static label fields. Pool all series when omitted.
        time_agg: Combine observations at each step with sum, mean, min,
            max or count before the grouped transforms.
        expanding: Include statistics over the available history prefix.
        ewm: Smoothing factor in (0, 1] for an exponential mean.
        rolling: Trailing window lengths.
        seasonal: Pairs of seasonal period and window length.
        statistics: Window statistics, defaulting to mean and sample std.
        quantiles: Additional window quantiles in (0, 1).
        offset: Age of the newest window member in window periods.
        differences: Positive lag, sequence of lags, or "auto" per fit.
            Inversion requires all intermediate leads and released anchors.
        season_length: Optional first seasonal lag to test in auto mode.
        global_transformer: Invertible scikit-learn target transformer fit
            across all series on each refit. Use alone.
        target_transforms: Ordered target pipeline in place of individual
            power, differencing, global transform and scale arguments.
        log1p: Take log(1+y) before differencing. Requires y above -1.
        boxcox: Estimate each series' power from positive released targets.
        scale: Scale each transformed series with "standard" (True),
            "minmax", "robust" or "mean_abs" (divide by the mean absolute
            value). False leaves the scale unchanged.
        freeze_scale: Keep training powers, centers and spreads
            through updates. By default, recompute both at each origin.
        sample_weight: Optional name of the training weight on each target
            row. Each trained lead needs positive total weight. Updates and
            forecasts need no weights.
        fitted: Retain original-scale training predictions in fitted_values().
        fit_kwargs: Scalar fit options keyed by model name. Supply weights
            through sample_weight for alignment with each target row.
        short: What to do with a series that starts too late to fill every
            input of its forecast. "raise" stops with its name. "skip" goes
            on without it and warns which series have no forecast.

    Returns:
        Fitted estimators with a predict method for future covariate plans.
    """
    design = polars_design.prepare(
        data,
        models,
        horizon,
        freq,
        known,
        past,
        static,
        strategy,
        lags,
        lag_transforms,
        group_lag_transforms,
        groupby,
        time_agg,
        expanding,
        ewm,
        rolling,
        seasonal,
        statistics,
        quantiles,
        offset,
        max_history,
        differences,
        log1p,
        scale,
        boxcox=boxcox,
        season_length=season_length,
        global_transformer=global_transformer,
        target_transforms=target_transforms,
        freeze_scale=freeze_scale,
        date_features=date_features,
        date_encoding=date_encoding,
        date_timezone=date_timezone,
        known_by_horizon=known_by_horizon,
        sample_weight=sample_weight,
        fit_kwargs=fit_kwargs,
        reuse=False,
    )
    return _polars_starts.deploy(
        design, short, retain=fitted, keep_last_n=keep_last_n
    )
