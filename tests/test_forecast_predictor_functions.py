# SPDX-License-Identifier: SUL-1.0
"""Tests that Predictor compares, saves and updates a user's own function."""

import functools

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast


def _data(length=40, late=0):
    steps = np.arange(length)
    frames = []
    for name, level, start in (("a", 3, 0), ("b", 8, late)):
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": pd.date_range("2025-01-01", periods=length)[start:],
                    "y": (level + steps % 7)[start:],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _last_week(history, future, *, freq, scale=1.0):
    """Repeats the value from seven days earlier for every series."""
    assert freq == "D"
    past = history.set_index(["unique_id", "ds"])["y"]
    lagged = [
        past.loc[(key, date - pd.Timedelta(7, "D"))]
        for key, date in zip(future["unique_id"], future["ds"])
    ]
    return future.assign(prediction=scale * np.array(lagged))


def test_function_around_a_model_gets_no_other_inputs():
    """Declared inputs that the function can't see don't change its result."""
    data = _data()
    data["visits"] = data["y"] * 2
    fallback = forecast.local_fallback(
        forecast.seasonal(7), period=7, min_history=10
    )

    def own(history, future, *, freq):
        return fallback(history, future, freq=freq)

    predictor = forecast.Predictor(3, past=("visits",))
    predictor.fit(data, {"own": own}, windows=2)
    np.testing.assert_allclose(
        predictor.predict()["prediction"], [8, 9, 3, 13, 14, 8]
    )


@pytest.mark.parametrize("late", [0, 9])
def test_function_wins_updates_and_reloads(tmp_path, late):
    data = _data(late=late)
    train = data[data["ds"] < "2025-02-08"]
    models = {"own": _last_week, "ridge": forecast.regression(lags=[1])}
    predictor = forecast.Predictor(3).fit(train, models, windows=2)
    board = predictor.leaderboard().set_index("model")
    assert board.at["own", "mae"] == 0 < board.at["ridge", "mae"]
    summary = predictor.fit_summary().set_index("model")
    assert summary.at["own", "strategy"] == "joint"
    assert "_last_week" in summary.loc["own"].tolist()

    path = tmp_path / "own.falak"
    predictor.save(path)
    restored = forecast.Predictor.load(path, trusted=True)
    restored.update(data[data["ds"] >= "2025-02-08"])
    result = restored.predict(model="own")
    level = result["unique_id"].map({"a": 3, "b": 8})
    offset = (result["ds"] - pd.Timestamp("2025-01-01")).dt.days % 7
    np.testing.assert_array_equal(result["prediction"], level + offset)


def test_partial_and_callable_object():
    class Mean:
        """A stateless forecaster written as a class."""

        def __call__(self, history, future, *, freq):
            means = history.groupby("unique_id")["y"].mean()
            return future.assign(prediction=future["unique_id"].map(means))

    models = {
        "half": functools.partial(_last_week, scale=0.5),
        "mean": Mean(),
    }
    predictor = forecast.Predictor(2).fit(_data(), models, windows=2)
    summary = predictor.fit_summary().set_index("model")
    assert "partial" in summary.loc["half"].tolist()
    assert "Mean" in summary.loc["mean"].tolist()
    assert predictor.predict(model="half")["prediction"].notna().all()


def test_one_object_serves_all_windows_names_and_the_live_forecast():
    calls = []

    class Last:
        """Records which object forecasts from which date."""

        def __call__(self, history, future, *, freq):
            assert freq == "D"
            calls.append((id(self), history["ds"].max()))
            last = history.groupby("unique_id")["y"].last()
            return future.assign(prediction=future["unique_id"].map(last))

    model = Last()
    predictor = forecast.Predictor(2).fit(
        _data(), {"one": model, "two": model}, windows=3
    )
    predictor.predict()
    assert len({key for key, _ in calls}) == 1
    # Three windows and the days after the last date, as the guide says.
    assert len({date for _, date in calls}) == 4


def test_reject_values_that_are_not_models():
    with pytest.raises(ValueError, match="Invalid forecaster"):
        forecast.Predictor(2).fit(_data(), {"bad": "ridge"}, windows=2)
    with pytest.raises(ValueError, match="one prediction per"):
        forecast.Predictor(2).fit(
            _data(), {"bad": lambda history, future, *, freq: 1}, windows=2
        )


def test_which_models_train_again_at_predict(monkeypatch):
    """An update keeps the coefficients of plain and transformed models."""
    fits, original = [], Ridge.fit

    def counted(self, *args, **kwargs):
        fits.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", counted)
    data = _data()
    train, new = (
        data[data["ds"] < "2025-02-08"],
        data[data["ds"] >= "2025-02-08"],
    )
    plain = forecast.regression(Ridge(), lags=(1, 7))
    changed = forecast.transform(plain, differences=1)
    predictor = forecast.Predictor(3).fit(
        train, {"plain": plain, "changed": changed}, windows=2
    )
    summary = predictor.fit_summary().set_index("model")["strategy"]
    assert (summary["plain"], summary["changed"]) == ("recursive", "joint")
    single = forecast.fit_regression(train, changed, horizon=3)
    fits.clear()
    for model in (predictor, single):
        model.update(new)
    predictor.predict(model="plain")
    result = predictor.predict(model="changed")
    expected = single.predict()
    assert not fits
    np.testing.assert_allclose(result["prediction"], expected["prediction"])
