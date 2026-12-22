# SPDX-License-Identifier: SUL-1.0
"""Distributed predictions and rolling evaluations with fixed regressions."""

from collections import abc
from typing import Any

from falak_ml.forecast import _distributed_transforms as target_ops
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ridge_frozen as frozen
from falak_ml.forecast import _ridge_windows as windows
from falak_ml.forecast import ray_pooled, spark_pooled


def predict_ray_regression(
    shards: abc.Iterable[Any],
    *,
    fitted: target_ops.Local,
    as_of: Any = None,
    horizon: int = 1,
    n_windows: int = 0,
    step: int | None = None,
    max_history: int | None = None,
    per_series: bool = False,
    max_pending: int = 32,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
) -> list[Any]:
    """Forecasts with fixed regression weights on Ray workers.

    The original fit must precede every evaluation window. Use released
    histories with numeric features and optional fixed differences or log1p.
    No training histories or native boosting objects travel with the model.

    Args:
        shards: A Ray Dataset, or pandas frames or Ray references with each
            ID in one shard.
        fitted: A fitted linear model or portable tree ensemble.
        as_of: First forecast timestamp for live forecasts.
        horizon: Number of forecast steps at each issue date.
        n_windows: Number of historical windows. Zero forecasts live.
        step: Distance between successive historical windows.
        max_history: Optional limit on history per series at each origin.
        per_series: Derive issue dates separately from each series' end.
        max_pending: Bound on concurrent Ray tasks per batch.
        before_predict: Transform each design frame before prediction.
        after_predict: Adjust predicted levels before recursive feedback.

    Returns:
        One Ray reference to a pandas DataFrame per shard.
    """
    callbacks = hooks.Callbacks(before_predict, after_predict)
    fitted, spec = frozen.regression(fitted, horizon, as_of)
    request = windows.Request(
        spec, n_windows, step, max_history, per_series, reuse=True
    )
    return ray_pooled.dispatch(shards, fitted, request, callbacks, max_pending)


def predict_spark_regression(
    data: Any,
    *,
    fitted: target_ops.Local,
    as_of: Any = None,
    horizon: int = 1,
    n_windows: int = 0,
    step: int | None = None,
    max_history: int | None = None,
    per_series: bool = False,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
) -> Any:
    """Forecasts with fixed regression weights on Spark workers.

    The original fit must precede every evaluation window. Use released
    histories with numeric features and optional fixed differences or log1p.
    No training histories or native boosting objects travel with the model.

    Args:
        data: Spark DataFrame containing complete histories by series.
        fitted: A fitted linear model or portable tree ensemble.
        as_of: First forecast timestamp for live forecasts.
        horizon: Number of forecast steps at each issue date.
        n_windows: Number of historical windows. Zero forecasts live.
        step: Distance between successive historical windows.
        max_history: Optional limit on history per series at each origin.
        per_series: Derive issue dates separately from each series' end.
        before_predict: Transform each design frame before prediction.
        after_predict: Adjust predicted levels before recursive feedback.

    Returns:
        A Spark DataFrame of one forecast per series, lead and issue date.
    """
    callbacks = hooks.Callbacks(before_predict, after_predict)
    fitted, spec = frozen.regression(fitted, horizon, as_of)
    request = windows.Request(
        spec, n_windows, step, max_history, per_series, reuse=True
    )
    return spark_pooled.dispatch(data, fitted, request, callbacks)
