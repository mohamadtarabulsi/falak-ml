# SPDX-License-Identifier: SUL-1.0
"""Checks that a predictor stores and refits a user's LightGBM regressor."""

import json
import zipfile

import numpy as np
import pandas as pd
from pandas import testing
import pytest

from falak_ml import forecast

lightgbm = pytest.importorskip("lightgbm")


def _sales():
    day = np.arange(100)
    noise = np.random.default_rng(3).normal(size=(2, 100))
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": pd.date_range("2025-01-01", periods=100),
                    "y": 40 + day / 5 + scale * (day % 7) + noise[index],
                }
            )
            for index, (key, scale) in enumerate((("east", 3), ("west", 9)))
        ],
        ignore_index=True,
    )


def _learner(**options):
    defaults = dict(n_estimators=25, min_child_samples=4, n_jobs=1, verbose=-1)
    return lightgbm.LGBMRegressor(**(defaults | options))


def _fit(learner, data, **options):
    model = forecast.regression(learner, lags=[1, 7], **options)
    return forecast.Predictor(3).fit(data, {"mine": model}, windows=2)


@pytest.mark.parametrize(
    "objective",
    [None, "rmse", "mae", "huber", "fair", "quantile", "mape"],
)
@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_reload_and_refit_match(tmp_path, objective, strategy):
    data = _sales()
    head, tail = (
        data[data["ds"] < "2025-04-05"],
        data[data["ds"] >= "2025-04-05"],
    )
    learner = _learner(
        objective=objective,
        learning_rate=np.float64(0.2),
        subsample=0.8,
        subsample_freq=1,
        random_state=5,
        max_bin=63,
    )
    predictor = _fit(learner, head, strategy=strategy)
    path = tmp_path / "sales.fv"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    testing.assert_frame_equal(restored.predict(), predictor.predict())
    restored.update(tail, refit=True)
    predictor.update(tail, refit=True)
    testing.assert_frame_equal(restored.predict(), predictor.predict())
    restored.save(path)
    testing.assert_frame_equal(
        forecast.Predictor.load(path).predict(), predictor.predict()
    )


@pytest.mark.parametrize(
    "options,message",
    [
        ({"objective": "poisson"}, "Cannot export LightGBM objective poisson"),
        ({"reg_sqrt": True}, "option reg_sqrt"),
        ({"linear_tree": True}, "option linear_tree"),
        ({"forcedsplits_filename": ""}, "option forcedsplits_filename"),
        ({"random_state": np.random.RandomState(0)}, "option random_state"),
        (
            {"objective": lambda actual, raw: (raw - actual, raw * 0 + 1)},
            "option objective",
        ),
    ],
)
def test_names_what_it_cannot_save(tmp_path, options, message):
    path = tmp_path / "sales.fv"
    predictor = _fit(_learner(**options), _sales(), scale=False)
    with pytest.raises(ValueError) as error:
        predictor.save(path, data_only=True)
    assert message in str(error.value) + str(error.value.__cause__)
    assert not path.exists()


def test_rejects_a_subclass(tmp_path):
    class Shifted(lightgbm.LGBMRegressor):
        """Changes predictions after fitting."""

        def predict(self, X, **options):  # pylint: disable=invalid-name
            return super().predict(X, **options) + 1

    learner = Shifted(n_estimators=5, min_child_samples=4, verbose=-1)
    with pytest.raises(ValueError, match="Unsupported predictor estimator"):
        _fit(learner, _sales()).save(tmp_path / "sales.fv", data_only=True)


@pytest.mark.parametrize(
    "change",
    [
        {"output_model": "other.txt"},
        {"n_estimators": [5]},
        {"learning_rate": float("inf")},
    ],
)
def test_load_checks_the_stored_options(tmp_path, change):
    """Reading an archive never passes an unknown option to LightGBM."""
    path, edited = tmp_path / "sales.fv", tmp_path / "edited.fv"
    _fit(_learner(), _sales()).save(path)
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(edited, "w") as out:
        for name in source.namelist():
            content = source.read(name)
            if name == "predictor.json":
                data = json.loads(content)
                data["recipes"][0][1]["parameters"].update(change)
                content = json.dumps(data).encode()
            out.writestr(name, content)
    with pytest.raises(ValueError):
        forecast.Predictor.load(edited)
