# SPDX-License-Identifier: SUL-1.0
"""Checks per-series target pipelines independently of their implementation."""

import numpy as np
import pandas as pd
import pytest
from sklearn import preprocessing
from sklearn.dummy import DummyRegressor

from falak_ml import forecast


def _panel(count=32):
    dates = pd.date_range("2025-01-01", periods=count)
    x = np.arange(count)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates[start:],
                    "y": level + x[start:] ** degree,
                }
            )
            for name, start, level, degree in (("a", 0, 5, 3), ("b", 3, 700, 2))
        ],
        ignore_index=True,
    )


def _zeros(strategy="direct"):
    return forecast.regression(
        DummyRegressor(strategy="constant", constant=0.0),
        lags=(1,),
        windows=(),
        ewm=(),
        scale=False,
        calendar=False,
        strategy=strategy,
    )


def _recipe(strategy="direct"):
    return forecast.transform(
        _zeros(strategy),
        global_transformer=preprocessing.StandardScaler(),
        steps=[
            preprocessing.MinMaxScaler(),
            2,
            preprocessing.RobustScaler(),
            1,
            preprocessing.StandardScaler(),
        ],
    )


def _expected(train, prefix, horizon, adjustment=0):
    """Predicts the mean second difference using original target units."""
    y = train.to_numpy()
    change = np.diff(y[2:] - y[:-2]).mean()
    values = list(prefix)
    for _ in range(horizon):
        step = values[-1] - values[-3] + change
        values.append(values[-2] + step + adjustment)
    return np.array(values[-horizon:])


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_nested_differences_restore_fitted_paths_and_predictions(strategy):
    data = _panel()
    fitted = forecast.fit_regression(
        data,
        _recipe(strategy),
        horizon=5,
        fitted=5 if strategy == "recursive" else True,
    )
    for rows in (fitted.fitted_values(), fitted.predict()):
        assert rows.horizon.max() == 5
        for (key, origin), path in rows.groupby(["unique_id", "origin"]):
            series = data[data.unique_id == key]
            prefix = series.loc[series.ds < origin, "y"]
            expected = _expected(series.y, prefix, int(path.horizon.max()))
            np.testing.assert_allclose(
                path.prediction, expected[path.horizon.to_numpy() - 1]
            )


def test_sparse_predictions_after_updates_rebuild_and_transfer():
    data = _panel()
    history = data[data.ds < "2025-01-27"]
    model = forecast.fit_regression(history, _recipe(), horizon=(1, 5))
    original = model.predict()
    replay = model.replace_history(data)
    for _, group in data[data.ds >= "2025-01-27"].groupby("ds"):
        model.update(group)
    updated = model.predict()
    pd.testing.assert_frame_equal(updated, replay.predict())
    assert set(updated.horizon) == {1, 5}
    for key, path in updated.groupby("unique_id"):
        train = history.loc[history.unique_id == key, "y"]
        prefix = data.loc[data.unique_id == key, "y"]
        expected = _expected(train, prefix, 5)
        np.testing.assert_allclose(path.prediction, expected[[0, 4]])
    local = model.subset(["a"]).predict()
    pd.testing.assert_frame_equal(local, updated[updated.unique_id == "a"])
    other = data[data.unique_id == "a"].assign(unique_id="new")
    transferred = model.transfer(other).predict()
    expected = _expected(other.y, other.y, 5)
    np.testing.assert_allclose(transferred.prediction, expected[[0, 4]])
    pd.testing.assert_frame_equal(updated, model.predict())
    assert updated.origin.min() > original.origin.max()


def test_recursive_feedback_updates_all_intermediate_anchors():
    data = _panel()
    model = forecast.fit_regression(data, _recipe("recursive"), horizon=7)
    baseline = model.predict()
    result = model.predict(after_predict=lambda series: series + 10)
    for key, path in result.groupby("unique_id"):
        y = data.loc[data.unique_id == key, "y"]
        np.testing.assert_allclose(path.prediction, _expected(y, y, 7, 10))
    pd.testing.assert_frame_equal(baseline, model.predict())


def test_nonlinear_local_steps_fit_independently_without_mutating_template():
    data = _panel()
    log = preprocessing.FunctionTransformer(np.log1p, inverse_func=np.expm1)
    scaler = preprocessing.StandardScaler()
    recipe = forecast.transform(_zeros(), steps=[log, scaler])
    expected = data.groupby("unique_id").y.apply(
        lambda y: np.expm1(np.log1p(y).mean())
    )
    result = forecast.fit_regression(data, recipe, horizon=3).predict()
    np.testing.assert_allclose(
        result.prediction, result.unique_id.map(expected)
    )
    assert not hasattr(scaler, "mean_")
    point = forecast.predict(
        data[data.unique_id == "a"],
        {"model": recipe},
        horizon=3,
    )
    np.testing.assert_allclose(point.prediction, expected["a"])


@pytest.mark.parametrize(
    "steps", [[], "x", False, [0], [True], [-1], [object()], [np.log1p]]
)
def test_invalid_stage_templates(steps):
    with pytest.raises(ValueError, match="step"):
        forecast.transform(_zeros(), steps=steps)


@pytest.mark.parametrize(
    "options",
    [
        {"log1p": True},
        {"scale": True},
        {"boxcox": True},
        {"differences": (1,)},
        {"differences": "auto"},
        {"season_length": 7},
    ],
)
def test_conflicting_local_transforms(options):
    with pytest.raises(ValueError, match="steps"):
        forecast.transform(_zeros(), steps=[1], **options)


def test_short_series_are_rejected_before_fitting_a_difference():
    data = _panel(6)
    with pytest.raises(ValueError, match="Too little history"):
        forecast.fit_regression(data, _recipe(), horizon=1)
    fitted = forecast.fit_regression(_panel(), _recipe(), horizon=1)
    with pytest.raises(ValueError, match="Too little history"):
        fitted.replace_history(_panel().groupby("unique_id").tail(3))


@pytest.mark.parametrize(
    "bad",
    [
        preprocessing.FunctionTransformer(np.log1p, check_inverse=False),
        preprocessing.FunctionTransformer(
            lambda column: np.column_stack([column, column]),
            check_inverse=False,
        ),
    ],
)
def test_unsupported_noninvertible_or_multicolumn_steps(bad):
    with pytest.raises(ValueError, match="invert|target transform"):
        forecast.fit_regression(
            _panel(), forecast.transform(_zeros(), steps=[bad]), horizon=1
        )


def test_archive_rejects_custom_code_but_keeps_fixed_lags(tmp_path):
    data = _panel()
    path = tmp_path / "stored.falak"
    recipe = forecast.transform(
        forecast.regression(), steps=[1, preprocessing.StandardScaler()]
    )
    fitted = forecast.fit_regression(data, recipe, horizon=2)
    with pytest.raises(ValueError, match="custom target steps"):
        forecast.save_regression(fitted, path, data_only=True)
    assert not path.exists()
    recipe = forecast.transform(forecast.regression(), steps=[2, 1])
    fitted = forecast.fit_regression(data, recipe, horizon=2)
    forecast.save_regression(fitted, path)
    restored = forecast.load_regression(path)
    pd.testing.assert_frame_equal(fitted.predict(), restored.predict())
