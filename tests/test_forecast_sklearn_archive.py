# SPDX-License-Identifier: SUL-1.0
"""Reference and adversarial archive tests for three scikit-learn recipes."""

# pylint: disable=protected-access

import hashlib
import json
import struct

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import svm

from falak_ml import forecast
from falak_ml.forecast import _predictor_models
from falak_ml.forecast import persistence


def _history():
    """Builds two series on quite different numerical scales."""
    values = np.random.default_rng(532).normal(size=60)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["A", "B"], 30),
            "ds": np.tile(pd.date_range("2024", periods=30), 2),
            "y": np.r_[values[:30], values[30:] * 15 + 100.0],
        }
    )


def _model(name, strategy="direct", **kwargs):
    return forecast.model(
        name,
        lags=(1, 2),
        windows=(),
        calendar=False,
        strategy=strategy,
        estimator_kwargs=kwargs,
    )


def _same(first, second):
    pd.testing.assert_frame_equal(
        first, second, check_exact=False, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "recipe",
    [
        _model("knn"),
        _model("knn", "recursive", weights="distance", algorithm="brute"),
        _model("knn", "stacked", n_neighbors=3, metric="manhattan"),
        _model("svr"),
        _model("svr", "stacked", kernel="linear"),
        _model("svr", "recursive", kernel="sigmoid", gamma=0.1),
        _model("svr", kernel="poly", gamma="auto", degree=2, coef0=0.2),
        _model("huber"),
        _model("huber", "stacked", fit_intercept=False),
        forecast.regression(neighbors.KNeighborsRegressor(), lags=(1, 2)),
        forecast.regression(svm.SVR(), lags=(1, 2)),
        forecast.regression(
            pipeline.make_pipeline(
                preprocessing.StandardScaler(with_std=False),
                linear_model.HuberRegressor(max_iter=500),
            ),
            lags=(1, 2),
            calendar=False,
            windows=(),
        ),
    ],
)
def test_round_trip(tmp_path, recipe):
    """Compares against actual estimators after two saves and a lag update."""
    path = tmp_path / "model"
    train = _history()
    last = train.ds == train.ds.max()
    trained = forecast.fit_regression(train[~last], recipe, horizon=3)
    forecast.save_regression(trained, path)
    restored = forecast.load_regression(path)
    _same(trained.predict(), restored.predict())
    for model in (trained, restored):
        model.update(train[last])
    forecast.save_regression(restored, path)
    _same(trained.predict(), forecast.load_regression(path).predict())


def test_zero_support(tmp_path):
    """An SVR predicting a constant can have no support vectors."""
    path = tmp_path / "constant"
    trained = forecast.fit_regression(
        _history().assign(y=2.0), _model("svr"), horizon=2
    )
    forecast.save_regression(trained, path)
    assert json.loads(persistence._read(path)[0])["sizes"] == [0, 0]
    _same(trained.predict(), forecast.load_regression(path).predict())


def test_predictor(tmp_path):
    """Exercises ensemble forecasts and refits with preserved options."""
    path = tmp_path / "members"
    history = _history()
    train = history.ds != history.ds.max()
    models = {
        "support": _model("svr", C=0.7, gamma="auto"),
        "robust": _model("huber", epsilon=1.5),
        "nearest": _model("knn", weights="distance", n_neighbors=3),
    }
    original = forecast.Predictor(2).fit(history[train], models, windows=2)
    original.save(path)
    loaded = forecast.Predictor.load(path)
    assert loaded.weights == original.weights
    for refit in (False, True):
        if refit:
            for item in (loaded, original):
                item.update(history[~train], refit=True)
        for name in (*models, "ensemble"):
            _same(original.predict(model=name), loaded.predict(model=name))


def _damaged(path, change, name="svr"):
    """Recomputes the digest so the loader must validate the actual contents."""
    fitted = forecast.fit_regression(_history(), _model(name), horizon=2)
    forecast.save_regression(fitted, path)
    header, payload = persistence._read(path)
    info = json.loads(header)
    assert info["version"] == 4
    values = np.frombuffer(payload, dtype="<f8").copy()
    change(info, values)
    header = json.dumps(info).encode("ascii")
    raw = struct.pack("<8sI", b"FALAKREG", len(header)) + header
    raw += values.tobytes()
    path.write_bytes(raw + hashlib.sha256(raw).digest())


@pytest.mark.parametrize(
    "change",
    [
        lambda m, v: m.update(sizes=[True, 1]),
        lambda m, v: m.update(sizes=[1]),
        lambda m, v: m.update(sizes=[1, 10**12]),
        lambda m, v: m.update(sizes=[0, 0]),
        lambda m, v: m.update(learner="SVR"),
        lambda m, v: m["learner"].update(name="unknown"),
        lambda m, v: m["learner"].update(scale={"copy": True}),
        lambda m, v: m["learner"]["scale"].update(copy=1),
        lambda m, v: m["learner"]["scale"].update(with_mean=False),
        lambda m, v: m["learner"]["scale"].update(with_std=False),
        lambda m, v: m["learner"]["parameters"].update(new=1),
        lambda m, v: m["learner"]["parameters"].update(degree=True),
        lambda m, v: m["learner"]["parameters"].update(gamma=2.5),
        lambda m, v: m["learner"]["parameters"].update(kernel="precomputed"),
        lambda m, v: m["learner"]["parameters"].update(shrinking="true"),
        lambda m, v: v.__setitem__(-1, -2.0),
        lambda m, v: v.__setitem__(-3, np.nan),
    ],
)
def test_invalid_manifest(tmp_path, change):
    """Rejects inconsistent shapes, disabled preprocessing and invalid state."""
    path = tmp_path / "invalid"
    _damaged(path, change)
    with pytest.raises(ValueError, match="Invalid regression archive"):
        forecast.load_regression(path)


@pytest.mark.parametrize(
    "change",
    [
        lambda m, v: m.update(sizes=[5, 5]),
        lambda m, v: v.__setitem__(-3, 2.0),
        lambda m, v: m["learner"]["parameters"].update(metric="precomputed"),
        lambda m, v: m["learner"]["parameters"].update(n_neighbors=100),
        lambda m, v: m["learner"]["parameters"].update(n_jobs=1000),
    ],
)
def test_invalid_neighbors(tmp_path, change):
    path = tmp_path / "invalid"
    _damaged(path, change, "knn")
    with pytest.raises(ValueError, match="Invalid regression archive"):
        forecast.load_regression(path)


def test_conflicting_recipes():
    """An ensemble cannot silently switch its estimator when refitted."""
    model = _model("knn")
    info = _predictor_models.encode(_model("knn", n_neighbors=1))
    with pytest.raises(ValueError, match="Conflicting"):
        _predictor_models.decode(model, info)


def test_invalid_intercept(tmp_path):
    """A Huber model with no intercept must have zero bias."""
    path = tmp_path / "invalid"

    def disable_intercept(info, _):
        info["learner"]["parameters"]["fit_intercept"] = False

    _damaged(path, disable_intercept, "huber")
    with pytest.raises(ValueError, match="Invalid regression archive"):
        forecast.load_regression(path)
