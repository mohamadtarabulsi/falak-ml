# SPDX-License-Identifier: SUL-1.0
"""Tests nested selection against explicit row memberships and model fits."""

import dataclasses
import datetime
import pathlib

import numpy as np
import pytest
from sklearn import dummy
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import dataset
from falak_ml import schema
from falak_ml import selection
from falak_ml import training

_EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
_WINDOWS = dict(
    train_days=10,
    test_days=3,
    inner_train_days=5,
    inner_test_days=2,
    embargo_days=2,
)


def _history() -> dataset.Dataset:
    start = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC)
    times = tuple(start + datetime.timedelta(days=i) for i in range(15))
    available = tuple(t - datetime.timedelta(seconds=1) for t in times)
    ends = list(times)
    ends[2] = times[12]
    ends[3] = times[7]
    feature = schema.Feature("signal", "sensor", "v1", "ratio")
    return dataset.Dataset(
        decision_times=times,
        available_at=available,
        label_ends=tuple(ends),
        features=("signal",),
        target="target",
        x=np.arange(15, dtype=float).reshape(-1, 1),
        y=np.array([1, 3, 9, 7, 1, 4, 2, 0, 0, 5, 8, 9, 0, 1, 2], dtype=float),
        schema=schema.FeatureSchema((feature,)),
        feature_times=tuple((t,) for t in available),
    )


def test_fits_and_pooled_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both levels purge inclusive label ends and respect the two-day gap."""
    history = _history()
    model = pipeline.make_pipeline(
        preprocessing.StandardScaler(),
        dummy.DummyRegressor(strategy="constant"),
    )
    fits = []
    original = preprocessing.StandardScaler.fit

    def record(scaler, x, y):
        fits.append((scaler, x[:, 0].tolist()))
        return original(scaler, x, y)

    monkeypatch.setattr(preprocessing.StandardScaler, "fit", record)
    result = selection.nested_search(
        history,
        model=model,
        task="regression",
        param_grid={"dummyregressor__constant": [4, 1]},
        **_WINDOWS,
    )
    inner = [[0, 1, 4], [0, 1, 3, 4, 5, 6]]
    outer = [0, 1, 3, 4, 5, 6, 7, 8, 9]
    assert [x for _, x in fits] == inner + inner + [outer]
    assert len({id(scaler) for scaler, _ in fits}) == 5
    assert not hasattr(model[0], "mean_")
    # Inner outcomes [0, 0] then [5]. Equal fold weights would tie.
    assert result.selections == (
        selection.Selection(
            0, 2, 3, (3.0, 2.0), 1, {"dummyregressor__constant": 1}
        ),
    )
    forecasts = result.evaluation.predictions
    assert [row.row for row in forecasts] == [12, 13, 14]
    assert [row.prediction for row in forecasts] == [1, 1, 1]
    assert [row.reference for row in forecasts] == [2, 2, 2]
    assert result.evaluation.score == pytest.approx(2 / 3)


def test_unresolved_and_future_outcomes_cannot_affect_selection() -> None:
    """The first excluded label is far inside the outer training period."""
    data = _history()
    changed = data.y.copy()
    changed[[2, 10, 11, 12, 13, 14]] = 1e4
    grid = {"ridge__alpha": [0.2, 10]}

    def run(history):
        return selection.nested_search(
            history, task="regression", param_grid=grid, **_WINDOWS
        )

    original = run(data)
    modified = run(dataclasses.replace(data, y=changed))
    assert original.selections == modified.selections
    assert original.evaluation.score != modified.evaluation.score
    for first, second in zip(
        original.evaluation.predictions,
        modified.evaluation.predictions,
        strict=True,
    ):
        assert first.prediction == second.prediction
        assert first.reference == second.reference


def test_binary_nested_and_final_fit() -> None:
    """A singleton search reproduces fixed-model folds and final predictions."""
    names = ("signal", "activity")
    data = dataset.read_csv(_EXAMPLES / "observations.csv", features=names)
    future = dataset.read_csv(
        _EXAMPLES / "future.csv", features=names, target=None
    )
    grid = {"logisticregression__max_iter": [500]}
    fixed = training.make_model().set_params(logisticregression__max_iter=500)
    reference = training.evaluate(data, model=fixed, test_days=28)
    nested = selection.nested_search(data, param_grid=grid, test_days=28)
    assert nested.evaluation == dataclasses.replace(
        reference, model_fingerprint=None
    )
    assert [record.fold for record in nested.selections] == [0, 1]
    with pytest.raises(ValueError, match="fingerprint"):
        training.refit(data, evaluation=nested.evaluation)
    fitted, record = selection.tune_and_refit(data, param_grid=grid)
    assert record.fold is None
    assert record.inner_predictions == 70
    expected = training.refit(data, model=fixed)
    np.testing.assert_array_equal(
        fitted.predict(future), expected.predict(future)
    )


def test_ties_use_first_parameter_setting() -> None:
    """Repeated candidates keep deterministic priority."""
    result = selection.nested_search(
        _history(),
        task="regression",
        param_grid=[{"strategy": ["mean"]}, {"strategy": ["mean"]}],
        model=dummy.DummyRegressor(),
        **_WINDOWS,
    )
    assert result.selections[0].winner == 0


@pytest.mark.parametrize(
    ("grid", "inner", "error"),
    [
        ([], 5, "at least one candidate"),
        ({"invalid": [0]}, 5, "Invalid parameter"),
        ({"ridge__alpha": [0.1, -1]}, 5, "alpha"),
        ({}, 10, "No usable folds"),
    ],
)
def test_unusable_search_is_never_silently_skipped(grid, inner, error) -> None:
    """The candidate population and validation windows stay fixed."""
    windows = _WINDOWS.copy()
    windows["inner_train_days"] = inner
    with pytest.raises(ValueError, match=error):
        selection.nested_search(
            _history(),
            task="regression",
            param_grid=grid,
            **windows,
        )
