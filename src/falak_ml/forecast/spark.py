# SPDX-License-Identifier: SUL-1.0
"""Fits independent forecasting models in Spark executors, one ID at a time."""

from collections import abc
import importlib
from typing import Any

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _objective
from falak_ml.forecast import _output
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import runner

_Models = Forecasters
_BASE = (
    "unique_id STRING, ds TIMESTAMP_NTZ, reference DOUBLE, "
    "origin TIMESTAMP_NTZ, horizon BIGINT, train_end TIMESTAMP_NTZ, "
    "n_train BIGINT, bridge BIGINT"
)


def _batch(data: Any) -> Any:
    """Returns the pyspark.sql module after checking the input type."""
    try:
        sql = importlib.import_module("pyspark.sql")
        importlib.import_module("pyarrow")
    except ImportError as error:
        raise ImportError("Install falak-ml[spark]") from error
    if not isinstance(data, sql.DataFrame) or data.isStreaming:
        raise ValueError("Expected a batch Spark DataFrame")
    return sql


def _names(
    data: Any, known: abc.Sequence[str], extra: tuple[str, ...]
) -> list[str]:
    """Lists the requested columns, which must exist and be distinct."""
    if (
        isinstance(known, str)
        or not isinstance(known, abc.Sequence)
        or not all(isinstance(name, str) for name in known)
    ):
        raise ValueError("known must be a sequence of column names")
    if len(set(data.columns)) != len(data.columns):
        raise ValueError("Expected distinct column names")
    names = ["unique_id", "ds", "y"]
    if "available_at" in data.columns:
        names.append("available_at")
    if known:
        names.extend(["known_at"] if "known_at" in data.columns else [])
        names.extend(known)
    if not all(isinstance(name, str) for name in extra):
        raise ValueError("Expected column names for additional inputs")
    names.extend(extra)
    if len(set(names)) != len(names):
        raise ValueError("Expected distinct covariate names")
    missing = set(names).difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return names


def _column(data: Any, name: str, sql: Any) -> Any:
    """Selects a column in a type that pandas receives without loss."""
    kind = data.schema[name].dataType
    column = data["`" + name.replace("`", "``") + "`"]
    if isinstance(kind, sql.types.TimestampType):
        # Keep the dates and hours that this session displays. Midnight in
        # another zone is not a regular UTC calendar all year.
        return column.cast("timestamp_ntz")
    if isinstance(kind, sql.types.LongType):
        # Arrow can round nullable BIGINTs when converting to pandas.
        return column.cast("string")
    return column


def _source(
    data: Any, known: abc.Sequence[str], *, extra: tuple[str, ...] = ()
) -> tuple[Any, dict[str, str]]:
    """Projects only the requested columns before Spark shuffles groups."""
    sql = _batch(data)
    names = _names(data, known, extra)
    if not isinstance(
        data.schema["unique_id"].dataType,
        (sql.types.StringType, sql.types.IntegralType),
    ):
        raise ValueError("Expected string or integer unique_id")

    # applyInPandas resolves each column name as a SQL expression. Protect
    # feature names containing dots and backticks until they reach pandas.
    aliases = {name: f"feature_{i}" for i, name in enumerate((*known, *extra))}
    columns = [
        _column(data, name, sql).alias(aliases.get(name, name))
        for name in names
    ]
    return data.select(*columns), {value: key for key, value in aliases.items()}


def _schema(mode: str, select: bool, intervals: bool) -> str:
    """Builds the SQL schema matching the enabled runner outputs."""
    fields = [_BASE]
    if mode != "predict":
        fields.append("actual DOUBLE, available_at TIMESTAMP_NTZ")
    fields.append("model STRING, prediction DOUBLE")
    if select:
        fields.append("selected_model STRING")
    if intervals:
        fields.append("lower DOUBLE, upper DOUBLE, n_calibration BIGINT")
    if mode == "run":
        fields.append("split STRING")
    return ", ".join(fields)


def _result(
    past: pd.DataFrame,
    future: pd.DataFrame,
    mode: str,
    explicit_releases: bool,
) -> pd.DataFrame:
    """Adapts native timestamps and optional live rows to Spark SQL."""
    if mode == "predict":
        result = future
    else:
        if not explicit_releases:
            # Last representable instant before the next period in Spark.
            past["available_at"] = past["available_at"].dt.floor("us")
        result = past
        if mode == "run":
            result = pd.concat(
                [
                    past[future.columns].assign(split="backtest"),
                    future.assign(split="future"),
                ],
                ignore_index=True,
            )
            # Align observed outcomes by row, leaving live outcomes null.
            for name in ("actual", "available_at"):
                result.insert(past.columns.get_loc(name), name, past[name])
    for name in ("ds", "origin", "train_end", "available_at"):
        if name in result:
            result[name] = _frequencies.exact(result[name], "us")
    return result


def _dispatch(
    mode: str,
    data: Any,
    models: _Models | None,
    *,
    horizon: int,
    windows: int,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    step: int | None = None,
    max_history: int | None = None,
    level: float | None = 0.9,
    calibration_window: int | None = None,
    ensemble: bool = False,
    select: bool = False,
    direction: bool = False,
    metric: _objective.Metric = "mae",
    direction_penalty: float | None = None,
) -> Any:
    """Validates the plan on the driver and fits each series on a worker."""
    horizon = _validation.positive(horizon, "horizon")
    if mode != "predict":
        windows = _validation.positive(windows, "windows")
    if models is not None:
        models = _output.lineup(models)
    if not isinstance(ensemble, bool) or not isinstance(select, bool):
        raise ValueError("ensemble and select must be booleans")
    _objective.Objective(direction, metric, direction_penalty)
    source, names = _source(data, known)
    known = tuple(known)

    def evaluate(frame: pd.DataFrame) -> pd.DataFrame:
        try:
            series = panel.prepare(
                frame.rename(columns=names), freq=freq, known=known
            )
            past, future = runner.evaluate(
                series,
                models,
                horizon,
                windows,
                step,
                max_history,
                level,
                calibration_window,
                ensemble,
                select,
                mode != "backtest",
                direction,
                metric,
                direction_penalty,
            )
            return _result(past, future, mode, "available_at" in frame)
        except Exception as error:
            key = frame["unique_id"].iat[0]
            error.add_note(f"Spark series {key!r}")
            raise

    schema = _schema(mode, select, level is not None)
    return source.groupBy("unique_id").applyInPandas(evaluate, schema=schema)


def spark_predict(
    data: Any,
    models: _Models | None = None,
    *,
    horizon: int,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    max_history: int | None = None,
) -> Any:
    """Fits fresh forecasters per ID and returns a lazy Spark DataFrame.

    Args:
        data: Batch Spark DataFrame containing unique_id, ds and y. Supply
            available_at for delayed targets and known_at for covariates.
        models: Named serializable forecasters, or the predict defaults.
        horizon: Number of future periods to score after any release gap.
        freq: Pandas frequency shared by the series.
        known: Numeric covariates published strictly before the origin.
        max_history: Number of released training periods to retain.

    Returns:
        Distributed point forecasts with the same fields as predict.
    """
    return _dispatch(
        "predict",
        data,
        models,
        horizon=horizon,
        windows=0,
        freq=freq,
        known=known,
        max_history=max_history,
        level=None,
    )


def spark_backtest(
    data: Any,
    models: _Models | None = None,
    *,
    horizon: int,
    windows: int,
    **kwargs: Any,
) -> Any:
    """Fits and scores historical forecasts within each Spark series.

    Args:
        data: Batch Spark DataFrame with the inputs of spark_predict.
        models: Named serializable forecasters, or the backtest defaults.
        horizon: Number of scored periods per historical origin.
        windows: Number of historical forecast origins per series.
        **kwargs: Additional backtest options, including step, known, freq,
            level, select, ensemble, metric and direction.

    Returns:
        A lazy Spark DataFrame with the same fields as backtest.
    """
    return _dispatch(
        "backtest", data, models, horizon=horizon, windows=windows, **kwargs
    )


def spark_run(
    data: Any,
    models: _Models | None = None,
    *,
    horizon: int,
    windows: int,
    ensemble: bool = True,
    select: bool = True,
    **kwargs: Any,
) -> Any:
    """Evaluates and forecasts each series in one distributed operation.

    Args:
        data: Batch Spark DataFrame with the inputs of spark_predict.
        models: Named serializable forecasters, or the run defaults.
        horizon: Number of scored periods per origin.
        windows: Number of historical origins before the live forecast.
        ensemble: Include an equal-weight forecast in each lineup.
        select: Include the best model for each series and lead based on
            outcomes published before each origin.
        **kwargs: Additional run options, including freq, step, known,
            max_history, level, calibration_window, direction and metric.

    Returns:
        A lazy Spark DataFrame. The split column identifies backtest rows
        and future rows. Only backtest rows carry actual and available_at.
    """
    return _dispatch(
        "run",
        data,
        models,
        horizon=horizon,
        windows=windows,
        ensemble=ensemble,
        select=select,
        **kwargs,
    )
