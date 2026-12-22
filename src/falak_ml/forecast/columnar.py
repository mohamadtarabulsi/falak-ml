# SPDX-License-Identifier: SUL-1.0
"""Build publication-aware grouped features directly on Polars panels."""

from __future__ import annotations

from collections import abc
from typing import TYPE_CHECKING

import pandas as pd

from falak_ml.forecast import (
    columnar_input,
    columnar_spec,
    lag_transforms as lt,
    polars_group,
    polars_input,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl


def polars_features(
    data: pl.DataFrame | pl.LazyFrame,
    *,
    lags: abc.Sequence[int] = (1, 7, 14),
    rolling: abc.Sequence[int] = (),
    expanding: bool = False,
    ewm: float | None = None,
    seasonal: abc.Sequence[tuple[int, int]] = (),
    statistics: abc.Sequence[str] | None = None,
    quantiles: abc.Sequence[float] | None = None,
    offset: int = 1,
    lag_transforms: lt.Requests | None = None,
    group_lag_transforms: polars_group.Requests | None = None,
    groupby: abc.Sequence[str] = (),
    time_agg: str = "sum",
    freq: str = "D",
    origin: pd.Timestamp | str | None = None,
) -> pl.DataFrame:
    """Calculate grouped features from strictly earlier published labels.

    Args:
        data: Polars frame or lazy scan containing ds, numeric y and optional
            unique_id and available_at. Use Date or Datetime for timestamps
            when possible. ISO strings are also accepted.
        lags: Point lags in periods.
        rolling: Trailing window lengths, each at least two.
        expanding: Include expanding statistics.
        ewm: Smoothing factor in (0, 1] for a recursive exponential mean.
        seasonal: Pairs of (period, length), e.g. (7, 4) uses four matching
            weekdays on a daily panel.
        statistics: Any ordered subset of mean, std (sample), sum, min and max.
            Defaults to mean and std over fixed windows and mean over prefixes.
        quantiles: Additional linearly interpolated quantiles in (0, 1).
        offset: Age of the newest input to windows and recursive means,
            in periods or seasonal cycles. Does not affect point lags.
        lag_transforms: Per-series transforms keyed by positive period lag.
        group_lag_transforms: Transforms applied to shared values aggregated
            across series at each timestamp.
        groupby: Static column names defining groups. With no keys, shared
            transforms pool all series.
        time_agg: Shared reduction, one of sum, mean, min, max or count.
        freq: Positive pandas frequency shared by all series.
        origin: Last output timestamp, defaulting to the next period after
            the common observed prefix.

    Returns:
        A Polars DataFrame sorted by unique_id and ds. Features are null
        until every required label has been published strictly before ds.
        Shared inputs wait for the last release in the group, including
        when counting observations.

    Raises:
        ValueError: For invalid panel data, configuration or numeric overflow.
        TypeError: For unsupported frame types.
    """
    spec = columnar_spec.validate(
        lags,
        rolling,
        seasonal,
        expanding,
        ewm,
        statistics,
        quantiles,
        offset,
        has_transforms=lag_transforms is not None
        or group_lag_transforms is not None,
    )
    plan = polars_group.build(
        spec, lag_transforms, group_lag_transforms, groupby, time_agg
    )
    fields = polars_input.columns((), (), (), plan.names, plan.groups)
    frame, size = columnar_input.grid(data, freq, origin, fields)
    result = frame.select("unique_id", "ds").hstack(plan.features(frame, size))
    engine = _library("polars")
    invalid = (~engine.col(engine.Float64).is_finite()).any()
    if any(result.select(invalid).row(0)):
        raise ValueError("Nonfinite lag feature, rescale the input")
    return result
