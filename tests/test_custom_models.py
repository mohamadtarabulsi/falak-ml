# SPDX-License-Identifier: SUL-1.0
"""Check time boundaries when callers supply scikit-learn estimators."""

import datetime

import numpy as np
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import tree

from falak_ml import dataset
from falak_ml import training


def _observations(start: int = 0, stop: int = 7) -> dataset.Dataset:
    """Build four training rows, two simultaneous decisions and a later one."""
    rows = slice(start, stop)
    times = [
        datetime.datetime(2025, 1, day, tzinfo=datetime.UTC)
        for day in (1, 2, 3, 4, 5, 5, 6)
    ]
    # The two decisions on January 5 share a UTC instant across offsets.
    times[5] = times[5].astimezone(
        datetime.timezone(datetime.timedelta(hours=3))
    )
    minute = datetime.timedelta(minutes=1)
    signal = np.array([-2.0, -1.0, 1.0, 2.0, -1.0, 1.0, 100.0])
    return dataset.Dataset(
        decision_times=tuple(times[rows]),
        available_at=tuple(time - minute for time in times[rows]),
        label_ends=tuple(time + minute for time in times[rows]),
        features=("signal",),
        target="target",
        x=signal[rows, None],
        y=np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])[rows],
    )


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_predictions_share_only_simultaneous_rows(task: str) -> None:
    """An outlier tomorrow must leave today's cross-sectional scaling intact."""
    history = _observations(stop=4)
    future = _observations(start=4)
    estimator = (
        linear_model.LogisticRegression()
        if task == "binary"
        else linear_model.Ridge()
    )
    # scale recomputes its statistics on every batch passed to transform.
    model = pipeline.make_pipeline(
        preprocessing.FunctionTransformer(preprocessing.scale), estimator
    )
    result = training.evaluate(
        _observations(), model=model, task=task, train_days=4, test_days=2
    )
    saved = training.refit(history, model=model, task=task)

    model.fit(history.x, history.y)
    expected = []
    for batch in (future.x[:2], future.x[2:]):
        if task == "binary":
            expected.extend(model.predict_proba(batch)[:, 1])
        else:
            expected.extend(model.predict(batch))
    assert expected[0] < expected[1]
    observed = [row.prediction for row in result.predictions]
    np.testing.assert_allclose(observed, expected)
    with pytest.raises(ValueError, match="Check units"):
        saved.predict(future)
    np.testing.assert_allclose(
        saved.predict(future, allow_extrapolation=True), expected
    )


@pytest.mark.parametrize("nested", [False, True])
def test_frozen_estimator_rejected(nested: bool) -> None:
    """Cloning a frozen estimator preserves information from held-out rows."""
    frozen = pytest.importorskip("sklearn.frozen")
    data = _observations()
    if nested:
        scaler = preprocessing.StandardScaler().fit(data.x)
        model = pipeline.make_pipeline(
            pipeline.make_pipeline(frozen.FrozenEstimator(scaler)),
            linear_model.LogisticRegression(),
        )
    else:
        classifier = tree.DecisionTreeClassifier(random_state=5)
        model = frozen.FrozenEstimator(classifier.fit(data.x, data.y))
    with pytest.raises(ValueError, match="Frozen estimators"):
        training.evaluate(data, model=model, train_days=4, test_days=2)
    with pytest.raises(ValueError, match="Frozen estimators"):
        training.refit(_observations(stop=4), model=model)
