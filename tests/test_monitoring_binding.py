# SPDX-License-Identifier: SUL-1.0
"""Checks that monitoring uses scores from the right data and estimator."""

import dataclasses
import datetime
import pathlib

import numpy as np
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import dataset
from falak_ml import monitoring
from falak_ml import schema
from falak_ml import training


def _history() -> dataset.Dataset:
    path = pathlib.Path(__file__).resolve().parents[1] / "examples"
    return dataset.read_csv(
        path / "observations.csv", features=("signal", "activity")
    )


def test_refit_checks_estimator_and_nested_parameters() -> None:
    """A new instance with the same settings can reuse a held-out score."""
    history = _history()
    result = training.evaluate(history)
    assert result.dataset_fingerprint and result.model_fingerprint
    fitted = training.refit(_history(), evaluation=result)
    assert fitted.baseline.loss == result.score
    tuned = training.make_model().set_params(logisticregression__C=0.1)
    for model in (training.make_model(kind="forest"), tuned):
        with pytest.raises(ValueError, match="model"):
            training.refit(history, model=model, evaluation=result)


def test_unserializable_estimator_keeps_standalone_scores() -> None:
    """A local function can fit but cannot identify an estimator for reuse."""
    history = _history()
    model = pipeline.make_pipeline(
        preprocessing.FunctionTransformer(lambda values: values),
        linear_model.LogisticRegression(max_iter=1000),
    )
    result = training.evaluate(history, model=model)
    assert result.model_fingerprint is None
    assert 0 <= result.score <= 1
    assert training.refit(history, model=model).baseline.loss is None
    with pytest.raises(ValueError, match="fingerprint"):
        training.refit(history, model=model, evaluation=result)


def _reject_changed_history(
    history: dataset.Dataset, result: training.Evaluation
) -> None:
    with pytest.raises(ValueError, match="dataset"):
        monitoring.snapshot(history, evaluation=result)
    with pytest.raises(ValueError, match="dataset"):
        training.refit(history, evaluation=result)


def test_history_includes_rows_outside_the_test_windows() -> None:
    """Training-only features, targets and timestamps can affect scores."""
    history = _history()
    result = training.evaluate(history)
    assert result.predictions[0].row > 0
    labels = history.y.copy()
    labels[0] = 1 - labels[0]
    for change in (
        {"x": np.zeros_like(history.x)},
        {"features": ("other", "activity")},
        {"target": "other"},
        {"y": labels},
    ):
        _reject_changed_history(dataclasses.replace(history, **change), result)
    for field in ("decision_times", "available_at", "label_ends"):
        times = getattr(history, field)
        revised = (times[0] - datetime.timedelta(seconds=1), *times[1:])
        _reject_changed_history(
            dataclasses.replace(history, **{field: revised}), result
        )


def test_schema_and_publication_times_affect_monitoring() -> None:
    """Changing one feature's publication can leave row availability intact."""
    history = _history()
    first, second = (
        schema.Feature(name, "station", "v1", "ratio")
        for name in history.features
    )
    published = tuple((at, at) for at in history.available_at)
    history = dataclasses.replace(
        history,
        schema=schema.FeatureSchema((first, second)),
        feature_times=published,
    )
    result = training.evaluate(history)
    changed = dataclasses.replace(first, version="v2")
    revised = schema.FeatureSchema((changed, second))
    time = history.available_at[0]
    times = ((time - datetime.timedelta(seconds=1), time), *published[1:])
    for variant in (
        dataclasses.replace(history, schema=revised),
        dataclasses.replace(history, feature_times=times),
    ):
        _reject_changed_history(variant, result)
