# SPDX-License-Identifier: SUL-1.0
"""Fits pooled Spark XGBoost forecasts with portable numeric tree tables."""

from collections import abc
import functools
import importlib
import re
from typing import Any

import numpy as np

from falak_ml.forecast import _booster_archive
from falak_ml.forecast import _booster_tables
from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _ridge_reduce
from falak_ml.forecast import _spark_frames as spark_frames
from falak_ml.forecast import _validation
from falak_ml.forecast import spark_pooled

# Share exactly the same worker batches, lag masks and state as Spark ridge.
# pylint: disable=protected-access

_DEFAULTS = {
    "n_estimators": 100,
    "max_depth": 6,
    "random_state": 0,
    "learning_rate": 0.3,
    "subsample": 1,
    "min_child_weight": 1,
    "tree_method": "hist",
}


def _settings(estimator: Any) -> tuple[Any, dict]:
    """Checks all explicit options before creating any Spark tasks."""
    try:
        module = importlib.import_module("xgboost.spark")
    except ImportError as error:
        raise ImportError(
            "Install falak-ml[spark] and xgboost-cpu>=3.2"
        ) from error
    # Subclasses may override fit or change the parameter contract.
    # pylint: disable-next=unidiomatic-typecheck
    if type(estimator) is not module.SparkXGBRegressor:
        raise TypeError("Expected a SparkXGBRegressor")
    params = {
        param.name: value
        for param, value in estimator.extractParamMap().items()
        if estimator.isSet(param)
    }
    if params.pop("arbitrary_params_dict", {}):
        raise ValueError("Unsupported custom Spark XGBoost parameters")
    for name, value in (
        ("device", "cpu"),
        ("booster", "gbtree"),
        ("objective", "reg:squarederror"),
    ):
        if params.pop(name, value) != value:
            raise ValueError(f"Expected Spark XGBoost {name}={value}")

    workers = _validation.positive(params.pop("num_workers", 1), "num_workers")
    verbosity = params.pop("verbosity", 0)
    if (
        isinstance(verbosity, bool)
        or not isinstance(verbosity, int)
        or verbosity not in range(4)
    ):
        raise ValueError("Expected an integer verbosity between 0 and 3")
    unsupported = params.keys() - _DEFAULTS.keys()
    if unsupported:
        raise ValueError(
            "Unsupported Spark XGBoost parameters: "
            + ", ".join(sorted(unsupported))
        )
    params = _DEFAULTS | params
    template = _booster_archive.restore(
        dict(family="xgboost", weighted=True, parameters=dict(params, n_jobs=1))
    )
    return template, dict(
        params, num_workers=workers, verbosity=verbosity, force_repartition=True
    )


def _float32(values: np.ndarray) -> np.ndarray:
    """Guards against overflow while converting worker inputs for XGBoost."""
    with np.errstate(over="ignore"):
        result = values.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Expected finite float32 training data")
    return result


def _matrices(block, leads, stacked):
    """Extracts origin-filtered rows with target-date weights attached."""
    for lead in leads:
        for group in block._groups:
            batch = _ridge_reduce.examples(group.training, lead, stacked)
            if batch is None:
                continue
            rows, weights, _ = batch
            if weights is None:
                weights = np.ones(len(rows), dtype=np.float32)
            else:
                weights = _float32(weights)
            yield lead, _float32(rows), weights


def _partition(frames: abc.Iterator, *, recipe: pooled.Recipe) -> abc.Iterator:
    """Keeps training matrices on workers and separates bounded metadata."""
    stacked = recipe.model.strategy == "stacked"
    for frame in frames:
        try:
            block = recipe.prepare(frame)
            leads = (
                (1,) if recipe.model.strategy == "recursive" else block._leads
            )
            arrays = list(_matrices(block, leads, stacked))
            state = pooled.context(block)
            counts = np.zeros(len(leads), dtype=np.int64)
            positive = np.zeros(len(leads), dtype=bool)
            for lead, matrix, weights in arrays:
                counts[lead - 1] += len(matrix)
                positive[lead - 1] |= weights.any()
            state = (state, counts, positive)
            yield spark_frames.record(state=state, arrays=arrays)
        except (TypeError, ValueError) as error:
            yield spark_frames.record(state=str(error), arrays=[])
            return


def _blocks(data: Any, recipe: pooled.Recipe) -> Any:
    """Prepares every history once and keeps the matrices on workers."""
    source, aliases = spark_pooled._source(data, recipe)
    partition = functools.partial(_partition, recipe=recipe)
    return spark_frames.cached(
        spark_frames.convert(
            source, aliases, partition, "state binary, arrays binary"
        )
    )


def _training_rows(batches, *, lead):
    """Views worker arrays as Spark rows with a fixed feature order."""
    arrow = importlib.import_module("pyarrow")
    for arrays in spark_frames.objects(batches):
        for step, matrix, weights in arrays:
            if lead not in (None, step):
                continue
            count, width = len(matrix), matrix.shape[1] - 1
            edges = np.arange(count + 1, dtype=np.int32) * width
            features = arrow.ListArray.from_arrays(
                edges, matrix[:, :-1].ravel()
            )
            yield arrow.RecordBatch.from_arrays(
                [
                    features,
                    arrow.array(matrix[:, -1]),
                    arrow.array(weights),
                ],
                names=["features", "label", "weight"],
            )


def _metadata(blocks, strategy):
    """Checks pooled eligibility and returns the context for offline use."""
    partials = [
        spark_frames.unpack(row) for row in blocks.select("state").collect()
    ]
    if not partials:
        raise ValueError("Expected at least one Spark history")
    for item in partials:
        if isinstance(item, str):
            raise ValueError(item)
    states, counts, positive = zip(*partials, strict=True)
    totals = np.sum(counts, axis=0)
    valid = np.any(positive, axis=0)
    for lead, count in enumerate(totals, start=1):
        if not count:
            raise ValueError(f"No training examples for lead {lead}")
        if not valid[lead - 1]:
            raise ValueError(f"No positive sample_weight for lead {lead}")
    if strategy == "stacked":
        totals = [sum(totals)]
    return pooled._restore(states), tuple(map(int, totals))


def _fit(frame, estimator, settings, count):
    """Runs a shared barrier fit and converts the resulting booster."""
    if settings["num_workers"] > count:
        raise ValueError("Expected at least one training example per worker")
    # Barrier training needs all workers at once. Local Spark can otherwise
    # spend minutes retrying an impossible scheduling request.
    context = frame.sparkSession.sparkContext
    local = re.fullmatch(r"local(?:\[(\d+)(?:,\s*\d+)?\])?", context.master)
    if local:
        threads = int(local.group(1) or 1)
        cpus = int(context.getConf().get("spark.task.cpus", "1"))
        if settings["num_workers"] * cpus > threads:
            raise ValueError("num_workers exceeds available local Spark slots")
    model = spark_frames.restarted(
        lambda: type(estimator)(**settings).fit(frame)
    )
    # The Spark wrapper lacks n_features_in_. Use the public Booster API
    # to transfer only the trained trees into an ordinary numeric estimator.
    regressor = importlib.import_module("xgboost").XGBRegressor(n_jobs=1)
    regressor.load_model(model.get_booster().save_raw())
    return _booster_tables.convert(regressor, "xgboost")


def fit_spark_xgboost(
    data: Any, *, as_of: Any = None, estimator: Any, **options: Any
) -> pooled.Local:
    """Trains pooled CPU histogram trees across Spark workers.

    Args:
        data: Stable batch Spark Classic DataFrame with unique_id, ds and y.
            Each complete series must fit on a worker. Optional available_at
            and known_at columns enforce release timing.
        as_of: First forecast timestamp. Every history must end one period
            before this timestamp. Releases must strictly precede it.
        estimator: SparkXGBRegressor template. Supports num_workers,
            n_estimators, max_depth, random_state, learning_rate,
            min_child_weight, subsample and verbosity. Falak sets the input
            columns and repartitions training rows for each fit.
        **options: Arguments to fit_spark_ridge other than alpha, including
            horizon, strategy, known, static, past, scale and sample_weight.

    Returns:
        An offline regression with numeric tree tables and bounded context
        per series. Direct mode fits one pooled booster per lead.

    Raises:
        ValueError: For unsupported options, unreleased or invalid inputs,
            empty designs or insufficient rows for the worker count.
        TypeError: For an incompatible estimator.
        ImportError: If Spark or XGBoost is missing.
    """
    template, settings = _settings(estimator)
    if "alpha" in options:
        raise ValueError("alpha applies only to ridge")
    recipe = pooled.recipe(as_of=as_of, **options)
    data, recipe = spark_pooled.settled(data, recipe)
    if recipe.sample_weight is not None:
        settings["weight_col"] = "weight"
    blocks = _blocks(data, recipe)
    try:
        state, counts = _metadata(blocks, recipe.model.strategy)
        estimators = tuple(
            _fit(
                blocks.select("arrays").mapInArrow(
                    functools.partial(
                        _training_rows, lead=lead if len(counts) > 1 else None
                    ),
                    "features array<float>, label float, weight float",
                ),
                estimator,
                settings,
                count,
            )
            for lead, count in enumerate(counts, start=1)
        )
    finally:
        blocks.unpersist()
    return pooled.assemble(recipe, state, estimators, counts, template)
