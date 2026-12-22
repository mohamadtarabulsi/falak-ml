# SPDX-License-Identifier: SUL-1.0
"""Verify independent fits, score calculations and inference boundaries."""

import dataclasses
import pathlib
import statistics

import numpy as np
import pytest
from sklearn import dummy
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import svm

from falak_ml import dataset
from falak_ml import training

_EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
_NAMES = ("signal", "activity")


def _history() -> dataset.Dataset:
    return dataset.read_csv(_EXAMPLES / "observations.csv", features=_NAMES)


def _future() -> dataset.Dataset:
    return dataset.read_csv(
        _EXAMPLES / "future.csv", features=_NAMES, target=None
    )


def test_transformers_only_fit_resolved_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check each scaler against a hand-selected prefix including the purge."""
    data = _history()
    fits = []
    original = preprocessing.StandardScaler.fit

    def record(scaler, values, targets):
        fits.append((scaler, values.copy(), targets.copy()))
        return original(scaler, values, targets)

    monkeypatch.setattr(preprocessing.StandardScaler, "fit", record)
    model = training.make_model()
    result = training.evaluate(data, model=model)
    saved = training.refit(data, model=model)
    assert len(fits) == result.folds + 1 == 9
    assert len({id(scaler) for scaler, _, _ in fits}) == 9
    assert not hasattr(model[0], "mean_")
    # The last decision before every test resolves at the test start.
    for fold, (_, values, labels) in enumerate(fits[:-1]):
        stop = 27 + 7 * fold
        np.testing.assert_array_equal(values, data.x[:stop])
        np.testing.assert_array_equal(labels, data.y[:stop])
    np.testing.assert_array_equal(fits[-1][1], data.x)
    np.testing.assert_array_equal(fits[-1][2], data.y)
    assert saved.model.steps[0][1] is fits[-1][0]


def test_no_future_targets_in_first_fit() -> None:
    """Changing an unresolved label and all future labels preserves the fit."""
    data = _history()
    before = training.evaluate(data)
    changed = data.y.copy()
    changed[27:] = 1 - changed[27:]
    after = training.evaluate(dataclasses.replace(data, y=changed))
    for left, right in zip(
        before.predictions[:7], after.predictions[:7], strict=True
    ):
        assert left.actual != right.actual
        assert left.prediction == right.prediction


def test_custom_pipeline_and_embargo() -> None:
    """Check the target frequencies that entered each training fold."""
    data = _history()
    model = pipeline.make_pipeline(
        preprocessing.RobustScaler(), dummy.DummyClassifier(strategy="prior")
    )
    result = training.evaluate(
        data, model=model, train_days=14, test_days=10, embargo_days=3
    )
    assert result.folds == 7
    assert [row.row for row in result.predictions] == list(range(17, 84))
    losses = []
    for row in result.predictions:
        prior = data.y[: 14 + 10 * row.fold].mean()
        assert row.prediction == pytest.approx(prior)
        losses.append((prior - row.actual) ** 2)
    assert result.score == pytest.approx(statistics.mean(losses))


def test_refit_uses_latest_resolution_and_ordered_features() -> None:
    """The last decision may resolve before an earlier decision."""
    data, future = _history(), _future()
    cutoff = future.decision_times[0]
    ends = (cutoff,) + data.label_ends[1:]
    saved = training.refit(dataclasses.replace(data, label_ends=ends))
    assert saved.last_label_end == cutoff
    with pytest.raises(ValueError, match="after"):
        saved.predict(future)
    swapped = dataclasses.replace(
        future, features=_NAMES[::-1], x=future.x[:, ::-1]
    )
    with pytest.raises(ValueError, match="order"):
        training.refit(data).predict(swapped)


@pytest.mark.parametrize("task", ["binary", "regression"])
@pytest.mark.parametrize("kind", ["linear", "forest", "mlp"])
def test_fitted_predictions(task: str, kind: str) -> None:
    """Compare each built-in prediction to an independently fitted model."""
    data, future = _history(), _future()
    if task == "regression":
        data = dataclasses.replace(data, y=data.x[:, 0] * 0.75 + 2)
    model = training.make_model(task=task, kind=kind)
    saved = training.refit(data, model=model, task=task)
    result = saved.predict(future)
    model.fit(data.x, data.y)
    if task == "binary":
        expected = model.predict_proba(future.x)[:, 1]
    else:
        expected = model.predict(future.x)
    np.testing.assert_allclose(result, expected)


def test_continuous_regression() -> None:
    """Recover a known line out of sample with a custom linear regressor."""
    data = _history()
    data = dataclasses.replace(data, y=0.75 * data.x[:, 1] - 13.125)
    result = training.evaluate(
        data, model=linear_model.LinearRegression(), task="regression"
    )
    assert result.metric == "Mean absolute error"
    assert result.score < 1e-10
    for row in result.predictions:
        assert row.prediction == pytest.approx(data.y[row.row])


def test_large_finite_mean() -> None:
    """Individual absolute errors fit into floats even when their sum cannot."""
    data = dataclasses.replace(_history(), y=np.full(84, 1e308))
    model = dummy.DummyRegressor(strategy="constant", constant=0)
    result = training.evaluate(data, task="regression", model=model)
    assert result.score == 1e308


def test_reversed_classes() -> None:
    """Identify the probability by class name even for a reversed ordering."""
    saved = training.refit(_history())
    saved.model.steps[-1][1].classes_ = np.array([1, 0])
    future = _future()
    expected = saved.model.predict_proba(future.x)[:, 0]
    np.testing.assert_array_equal(saved.predict(future), expected)


@pytest.mark.parametrize(
    "values",
    [
        [[0, 1]],
        [0.5, 0.5],
        [[0.5, np.nan], [0, 1]],
        [[0.7, 0.4], [0, 1]],
        [[-0.1, 1.1], [0, 1]],
        [["0", "1"], ["1", "0"]],
    ],
)
def test_bad_probabilities(
    values: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject malformed classifier output before scoring or export."""
    saved = training.refit(_history())
    monkeypatch.setattr(saved.model, "predict_proba", lambda _: values)
    with pytest.raises(ValueError, match="[Pp]robabilities"):
        saved.predict(_future())


def test_invalid_classes() -> None:
    """Reject otherwise plausible probabilities for an unexpected class."""
    saved = training.refit(_history())
    saved.model.steps[-1][1].classes_ = np.array([0, 2])
    with pytest.raises(ValueError, match="classes"):
        saved.predict(_future())


@pytest.mark.parametrize(
    "values",
    [
        [[0.0], [1.0]],
        [np.inf, 1.0],
        [np.nan, 1.0],
        pytest.param(
            [np.finfo(np.longdouble).max, np.longdouble(1)],
            marks=pytest.mark.skipif(
                np.finfo(np.longdouble).max == np.finfo(float).max,
                reason="Long double is as short as double here",
            ),
        ),
    ],
)
def test_bad_regression(values: list, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject non-scalar outputs and values outside the float64 range."""
    saved = training.refit(_history(), task="regression")
    monkeypatch.setattr(saved.model, "predict", lambda _: values)
    with pytest.raises(ValueError, match="predictions"):
        saved.predict(_future())


@pytest.mark.parametrize(
    "settings",
    [
        {"task": "multiclass"},
        {"train_days": 0},
        {"test_days": -1},
        {"test_days": 1.5},
        {"embargo_days": True},
        {"embargo_days": -1},
        {"train_days": 10**12},
        {"train_days": 84},
        {"model": linear_model.Ridge()},
        {"task": "regression", "model": linear_model.LogisticRegression()},
        {"model": svm.LinearSVC()},
    ],
)
def test_invalid_setup(settings: dict) -> None:
    """Reject unsupported tasks, models and unusable windows."""
    with pytest.raises(ValueError):
        training.evaluate(_history(), **settings)


def test_invalid_data() -> None:
    """A direct call must validate timestamps, shapes, names and targets."""
    data = _history()
    for bad in (
        _future(),
        dataclasses.replace(data, x=data.x[:, :1]),
        dataclasses.replace(data, x=np.full_like(data.x, np.nan)),
        dataclasses.replace(data, available_at=data.decision_times),
        dataclasses.replace(data, label_ends=data.label_ends[:-1]),
        dataclasses.replace(data, decision_times=data.decision_times[::-1]),
        dataclasses.replace(data, target="decision_time"),
        dataclasses.replace(data, features=("signal", "target")),
        dataclasses.replace(data, y=data.y + 1),
        dataclasses.replace(data, y=np.full_like(data.y, np.inf)),
    ):
        with pytest.raises(ValueError):
            training.refit(bad)
        with pytest.raises(ValueError):
            training.evaluate(bad)


def test_early_fold_with_only_one_class() -> None:
    """Both labels exist in the dataset but just one is available at first."""
    data = _history()
    labels = data.y.copy()
    labels[:27] = 0
    labels[27] = 1
    with pytest.raises(ValueError, match="Fold 0 needs both classes"):
        training.evaluate(dataclasses.replace(data, y=labels))
