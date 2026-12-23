# SPDX-License-Identifier: SUL-1.0
"""Expose learner-ready matrices without key, target or weight columns."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _pooled
from falak_ml.forecast.data import _library

Inputs = abc.Iterator[tuple[int | None, Any, Any, Any | None]]


def _trains(estimator: Any, kind: abc.Callable[[Any], bool]) -> bool:
    """Accepts what scikit-learn can clone, including models of other bases."""
    if isinstance(estimator, type) or not all(
        callable(getattr(estimator, name, None))
        for name in ("get_params", "fit")
    ):
        return False
    try:
        return kind(estimator)
    except AttributeError:  # The object has no scikit-learn tags.
        return False


def regressor(estimator: Any) -> bool:
    """Tells whether a forecaster can train this object on numbers."""
    return _trains(estimator, base.is_regressor) and callable(
        getattr(estimator, "predict", None)
    )


def classifier(estimator: Any) -> bool:
    """Tells whether a forecaster can train this object on labels."""
    return _trains(estimator, base.is_classifier)


def _frame(matrix: np.ndarray, *, names: tuple[str, ...], polars: bool) -> Any:
    """Rebuild a named design in the exact order used by the forecaster."""
    if polars:
        return _library("polars").DataFrame(matrix, schema=names, orient="row")
    # Prediction can reuse the same matrix for several estimators.
    return pd.DataFrame(matrix, columns=names, copy=True)


def named(
    estimator: Any, names: tuple[str, ...], *, polars: bool = False
) -> pipeline.Pipeline:
    """Adapt the input with a pipeline to retain cloning and weight routing."""
    if not regressor(estimator):
        raise ValueError("Expected a scikit-learn regressor instance.")
    frame = preprocessing.FunctionTransformer(
        _frame, kw_args={"names": names, "polars": polars}
    )
    return pipeline.Pipeline([("frame", frame), ("estimator", estimator)])


def pandas_batches(
    batches: abc.Iterator[_pooled.Batch],
    names: tuple[str, ...],
    strategy: str,
    leads: abc.Sequence[int],
    as_numpy: bool,
) -> Inputs:
    """Yield independent training inputs, materializing one batch at a time."""
    if not isinstance(as_numpy, bool):
        raise TypeError("as_numpy must be a boolean")
    for index, batch in enumerate(batches):
        lead = None if strategy == "stacked" else leads[index]
        if as_numpy:
            yield lead, batch.design, batch.targets, batch.weights
            continue
        weights = None
        if batch.weights is not None:
            weights = pd.Series(batch.weights, name="sample_weight")
        yield (
            lead,
            pd.DataFrame(batch.design, columns=names),
            pd.Series(batch.targets, name="target"),
            weights,
        )


def polars_batches(
    batches: abc.Iterable[tuple[int, Any]],
    names: tuple[str, ...],
    strategy: str,
    weight: str | None,
    as_numpy: bool,
) -> Inputs:
    """Yield the released Polars batches or independent writable arrays."""
    if not isinstance(as_numpy, bool):
        raise TypeError("as_numpy must be a boolean")
    engine = _library("polars")
    for horizon, train in batches:
        lead = None if strategy == "stacked" else horizon
        weights = None
        if weight is not None:
            weights = train[weight]
            if not np.isfinite(weights.sum()):
                raise ValueError("Total sample_weight exceeds numeric range")
        design = train.select(names).cast(engine.Float64)
        target = train["y"]
        if as_numpy:
            yield (
                lead,
                design.to_numpy(writable=True),
                target.to_numpy(writable=True),
                None if weights is None else weights.to_numpy(writable=True),
            )
        else:
            yield lead, design, target, weights
