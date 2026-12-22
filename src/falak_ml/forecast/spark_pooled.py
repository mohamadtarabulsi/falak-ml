# SPDX-License-Identifier: SUL-1.0
"""Trains shared, portable ridge regressions on partitioned Spark histories."""

from collections import abc
import dataclasses
import functools
import importlib
from typing import Any

import pandas as pd

from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ridge_frozen as frozen
from falak_ml.forecast import _ridge_preprocessing as prep
from falak_ml.forecast import _ridge_windows as windows_api
from falak_ml.forecast import _shared_spans
from falak_ml.forecast import _spark_frames as spark_frames
from falak_ml.forecast import panel
from falak_ml.forecast import spark

# The worker functions share the readers of the local models.
# pylint: disable=protected-access


def _source(data: Any, recipe: pooled.Recipe):
    """Groups complete histories with only the required columns."""
    schema = recipe.schema
    weight = recipe.sample_weight
    weights = () if weight is None else (weight,)
    source, aliases = spark._source(
        data, schema.known, extra=schema.static + schema.past + weights
    )
    return spark_frames.grouped(source), aliases


def settled(data: Any, recipe: pooled.Recipe) -> tuple[Any, pooled.Recipe]:
    """Finds a missing as_of and leaves out short series if asked to."""
    if not _shared_spans.needed(recipe):
        return data, recipe
    source, _ = spark._source(data, ())
    functions = importlib.import_module("pyspark.sql.functions")
    spans = (
        source.where("unique_id IS NOT NULL")
        .groupBy("unique_id")
        .agg(
            functions.count(functions.lit(1)).alias("rows"),
            functions.max("ds").alias("last"),
        )
        .toPandas()
    )
    spans["last"] = panel._timestamps(spans["last"])
    keys = spans["unique_id"]
    spans["unique_id"] = panel._series_ids(spans)
    recipe, lost = _shared_spans.settle(recipe, spans)
    if lost:
        # Rows without an ID stay, so that the fit can refuse them.
        column = functions.col("unique_id")
        dropped = column.isin(keys[spans["unique_id"].isin(lost)].to_list())
        data = data.where(column.isNull() | ~dropped)
    return data, recipe


def _summarize(
    frames: abc.Iterator[pd.DataFrame], *, recipe: pooled.Recipe
) -> abc.Iterator[pooled.Partial | str]:
    """Keeps raw data on workers and forwards ordinary validation errors."""
    for frame in frames:
        try:
            yield pooled.summarize(frame, recipe)
        except (TypeError, ValueError) as error:
            yield str(error)
            return


def fit_spark_ridge(
    data: Any,
    *,
    as_of: Any = None,
    horizon: int = 1,
    freq: str = "D",
    alpha: float = 1.0,
    lags: abc.Sequence[int] = (1, 2, 7),
    windows: abc.Sequence[int] = (7,),
    ewm: abc.Sequence[float] = (0.3,),
    lag_features: abc.Mapping[str, Any] | None = None,
    log1p: bool = False,
    differences: int | abc.Sequence[int] = (),
    strategy: str = "recursive",
    calendar: bool = True,
    scale: bool = True,
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    short: str = "raise",
) -> pooled.Local:
    """Fits a single global ridge forecasting recipe on Spark workers.

    Args:
        data: Batch Spark Classic DataFrame with unique_id, ds and y.
            Series can have unequal lengths. Each series must fit on one
            worker and have a contiguous history up to the same date.
        as_of: First forecast timestamp. Each history must end one step
            earlier. Optional available_at and known_at must precede as_of.
            Defaults to the date after the last row of all series.
        horizon: Positive number of forecast steps.
        freq: Pandas frequency shared by all series.
        alpha: Finite positive ridge penalty. The intercept is unpenalized.
        lags: Positive target lags.
        windows: Trailing window lengths for rolling statistics.
        ewm: Exponential smoothing factors.
        lag_features: Optional lag_regression settings for rolling, seasonal,
            expanding, statistics, quantiles, offset and scalar ewm. Replaces
            the default windows and ewm. Keep point lags in lags.
        log1p: Apply log(1 + y) before differencing. Requires y above -1.
        differences: Positive lag or sequence of lags applied before scaling.
            Predictions are restored to the original units.
        strategy: Recursive, direct or stacked, as lowercase strings.
        calendar: Include calendar cycles.
        scale: Standardize y independently within each training history.
        known: Numeric covariates with a known_at column and future values.
        static: Numeric features constant within each series.
        past: Historical numeric features. For multiple steps choose direct
            or stacked when using these features.
        sample_weight: Optional nonnegative target-date weight column.
        short: What to do with a series that has too few rows for the lags or
            ends before the others. "raise" stops with its name. "skip" goes
            on without it and warns which series are left out.

    Returns:
        A portable local regression with one shared estimator per fitted
        lead for direct forecasts, or one for recursive and stacked forecasts.
        The driver receives reduced QR factors and bounded per-series state.

    Raises:
        ValueError: For invalid parameters, unreleased or incomplete inputs,
            insufficient eligible rows or invalid numerical values.
        ImportError: If the Spark extra is unavailable.
    """
    recipe = pooled.recipe(
        as_of=as_of,
        horizon=horizon,
        freq=freq,
        alpha=alpha,
        lags=lags,
        windows=windows,
        ewm=ewm,
        lag_features=lag_features,
        log1p=log1p,
        differences=differences,
        strategy=strategy,
        calendar=calendar,
        scale=scale,
        known=known,
        static=static,
        past=past,
        sample_weight=sample_weight,
        short=short,
    )
    data, recipe = settled(data, recipe)
    source, aliases = _source(data, recipe)
    task = functools.partial(_summarize, recipe=recipe)
    result = spark_frames.reduce(source, aliases, task, pooled.merge)
    return pooled.finish(result, recipe, "Spark")


def _outputs(frames, *, request, plan, models, mode, callbacks):
    """Converts worker results to frames matching the Spark schema."""
    for frame in frames:
        result = windows_api.predict(frame, request, plan, models, callbacks)
        result = spark._result(result, result, mode, "available_at" in frame)
        yield spark_frames.results(result)


def predict_spark_ridge(
    data: Any,
    *,
    horizon: int = 1,
    n_windows: int = 0,
    step: int | None = None,
    max_history: int | None = None,
    per_series: bool = False,
    fitted: pooled.Local | None = None,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
    **ridge_options: Any,
) -> Any:
    """Fits pooled ridge regressions and returns worker-side predictions.

    Args:
        data: Stable Spark Classic DataFrame as for fit_spark_ridge.
            Histories can start on different dates and end together by default.
            Append known values with null y for live prediction. Persist
            mutable inputs before calling.
        horizon: Scored periods from each origin, excluding publication delays.
        n_windows: Zero for live prediction or a positive number of historical
            windows. Each origin refits unless fitted is supplied.
        step: Historical origin spacing, defaulting to horizon.
        max_history: Maximum released periods retained per ID in each fold.
        per_series: Allow different observed ends and release delays for
            live forecasts issued on an explicit shared as_of date. With
            fitted and no as_of, anchor live or historical windows to each
            series' own end date.
        fitted: Reuse a fitted Ridge model without refitting. Rebuild lag
            and scale state on the supplied panel. Only as_of can be
            supplied in ridge_options with fitted.
        before_predict: Serializable worker callback on model features.
            Preserve the index and columns of each local batch.
        after_predict: Serializable worker callback on predictions in
            original units. Preserve the index. Adjusted values feed back
            into recursive steps, including unscored release gaps.
        **ridge_options: fit_spark_ridge model and input options. Optional
            as_of checks the first date after the common observed prefix.

    Returns:
        Spark DataFrame with lazy predictions. Historical rows include actual
        and available_at for retrospective scoring.
    """
    callbacks = hooks.Callbacks(before_predict, after_predict)
    spec = frozen.recipe(fitted, horizon, ridge_options)
    request = windows_api.Request(
        spec, n_windows, step, max_history, per_series, reuse=fitted is not None
    )
    return dispatch(data, fitted, request, callbacks)


def dispatch(
    data: Any,
    fitted: pooled.Local | None,
    request: windows_api.Request,
    callbacks: hooks.Callbacks,
) -> Any:
    """Schedules checked requests and retains predictions on workers."""
    source, aliases = _source(data, request.spec)
    scan = functools.partial(windows_api.scan, request=request, check_ids=False)
    plan = windows_api.checked(
        spark_frames.reduce(
            source, aliases, functools.partial(map, scan), windows_api.merge
        )
    )
    if fitted is None:
        contract = functools.partial(
            windows_api.contract, request=request, plan=plan
        )
        total = spark_frames.reduce(
            source,
            aliases,
            functools.partial(map, contract),
            windows_api.combine,
        )
        models = windows_api.solve(total, request)
    else:
        models = frozen.models(fitted, request, plan)
    mode = "backtest" if request.n_windows else "predict"
    outputs = functools.partial(
        _outputs,
        request=request,
        plan=plan,
        models=models,
        mode=mode,
        callbacks=callbacks,
    )
    schema = spark._schema(mode, False, False)
    return spark_frames.convert(source, aliases, outputs, schema)


def _prepare(frames, *, recipe):
    """Stores each design in its own row and the merged factors in the last."""
    total = None
    for frame in frames:
        try:
            block, part = prep.prepare(frame, recipe)
        except (TypeError, ValueError) as error:
            total = str(error)
            break
        yield spark_frames.record(part=None, block=block)
        total = pooled.merge(total, part)
    yield spark_frames.record(part=total, block=None)


def _inspect(batches, *, columns):
    """Lists the examples of stored designs in the Spark column order."""
    for block in spark_frames.objects(batches):
        frame = prep.inspect(block, columns)
        if len(frame):
            yield spark_frames.results(frame)


@dataclasses.dataclass(eq=False, repr=False)
class PreparedSparkRidge(prep.PreparedRidge):
    """Reusable pooled factors and feature blocks in a persisted Spark table."""

    def to_frame(self) -> Any:
        """Returns a distributed Spark DataFrame of eligible examples."""
        self._require_open()
        types = importlib.import_module("pyspark.sql.types")
        fixed = {
            "unique_id": types.StringType(),
            "ds": types.TimestampNTZType(),
            "origin": types.TimestampNTZType(),
            "horizon": types.LongType(),
        }
        schema = types.StructType(
            [
                types.StructField(
                    name, fixed.get(name, types.DoubleType()), False
                )
                for name in self._columns
            ]
        )
        blocks = self._blocks.where("block IS NOT NULL").select("block")
        inspect = functools.partial(_inspect, columns=self._columns)
        return blocks.mapInArrow(inspect, schema)

    def close(self) -> None:
        """Unpersists cached designs without invalidating fitted models."""
        if self._blocks is not None:
            self._blocks.unpersist()
        super().close()


def preprocess_spark_ridge(
    data: Any, *, as_of: Any = None, **kwargs: Any
) -> PreparedSparkRidge:
    """Prepares distributed ridge features and reusable QR factors on Spark.

    Args:
        data: Batch Spark Classic DataFrame as in fit_spark_ridge.
        as_of: First forecast timestamp. Defaults to the date after the last
            row of all series.
        **kwargs: Remaining fit_spark_ridge arguments, including horizon,
            strategy, scale, covariates, alpha and sample_weight.

    Returns:
        A context manager with to_frame() for inspection and fit() for
        repeated local solves. Close it to unpersist worker-side blocks.
    """
    recipe = pooled.recipe(as_of=as_of, **kwargs)
    data, recipe = settled(data, recipe)
    source, aliases = _source(data, recipe)
    prepare = functools.partial(_prepare, recipe=recipe)
    blocks = spark_frames.cached(
        spark_frames.convert(
            source, aliases, prepare, "part binary, block binary"
        )
    )
    try:
        parts = blocks.where("part IS NOT NULL").select("part")
        result = spark_frames.merged(parts, pooled.merge)
        return PreparedSparkRidge(recipe, prep.checked(result, "Spark"), blocks)
    except BaseException:
        blocks.unpersist()
        raise
