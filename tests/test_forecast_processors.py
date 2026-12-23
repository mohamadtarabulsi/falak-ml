# SPDX-License-Identifier: SUL-1.0
"""Boosted trees predict small tables without waiting for other threads."""

import pathlib

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing
import threadpoolctl

from falak_ml import forecast
from falak_ml import survival
from falak_ml import tables
from falak_ml.effects import _uplift_learners
from falak_ml.forecast import _forest_steps
from falak_ml.forecast import _pooled
from falak_ml.forecast import _pooled_quantiles
from falak_ml.forecast import _processors
from falak_ml.forecast import _target_change
from falak_ml.recommend import _chances

_USED = []
_TAUGHT = []


def _threads() -> int:
    """Returns how many threads scikit-learn's trees may use right now.

    LightGBM and PyTorch bring their own thread libraries, which don't matter
    here. Which of them is loaded depends on the tests that ran before.
    """
    pools = [
        pool
        for pool in threadpoolctl.threadpool_info()
        if pool["user_api"] == "openmp"
    ]
    own = [
        pool
        for pool in pools
        if {"sklearn", "scikit_learn.libs"}
        & set(pathlib.Path(pool["filepath"]).parts)
    ]
    return max(pool["num_threads"] for pool in own or pools)


class _Trained:
    """Trains on one thread, so a busy computer can't slow down the tests."""

    # pylint: disable-next=invalid-name
    def fit(self, X, y, sample_weight=None):
        _TAUGHT.append(_threads())
        with threadpoolctl.threadpool_limits(1, "openmp"):
            return super().fit(X, y, sample_weight)


class _Trees(_Trained, ensemble.HistGradientBoostingRegressor):
    """Notes the number of threads during each prediction."""

    def predict(self, X):
        _USED.append(_threads())
        return super().predict(X)


class _Classes(_Trained, ensemble.HistGradientBoostingClassifier):
    """Notes the number of threads during each prediction."""

    def predict_proba(self, X):
        _USED.append(_threads())
        return super().predict_proba(X)

    def decision_function(self, X):
        _USED.append(_threads())
        return super().decision_function(X)


class _Ridge(linear_model.Ridge):
    """Notes the number of threads of a model without trees."""

    def predict(self, X):
        _USED.append(_threads())
        return super().predict(X)


@pytest.fixture(autouse=True)
def _several():
    """Offers three threads and expects to find them again."""
    _USED.clear()
    _TAUGHT.clear()
    with threadpoolctl.threadpool_limits(3, "openmp"):
        yield
        assert _threads() == 3


def _daily(days: int = 40) -> pd.DataFrame:
    """Two series with a weekly pattern."""
    step = np.arange(days)
    one = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=days),
            "y": 20.0 + step % 7,
        }
    )
    return pd.concat([one, one.assign(unique_id="b", y=one["y"] * 2)])


def _regression(trees):
    forecast.fit_regression(
        _daily(), forecast.regression(trees), horizon=2
    ).predict()


def _polars(trees):
    polars = pytest.importorskip("polars")
    fitted = forecast.fit_polars(
        polars.from_pandas(_daily()),
        models={"trees": trees},
        horizon=2,
        lags=(1, 7),
    )
    fitted.predict()


def _counts(trees):
    forecast.backtest(
        _daily(),
        {"counts": forecast.poisson_model(trees.set_params(loss="poisson"))},
        horizon=2,
        windows=1,
    )


def _changes(trees):
    _regression(_target_change.Change(trees))


@pytest.mark.parametrize("run", [_regression, _polars, _counts, _changes])
def test_a_forecast_uses_one_thread_per_step(run):
    run(_Trees(max_iter=3, min_samples_leaf=5))
    assert _USED == [1, 1]


@pytest.mark.parametrize("weights", [None, np.ones(30)])
def test_only_tiny_tables_are_learned_on_one_thread(monkeypatch, weights):
    rows = np.arange(60.0).reshape(-1, 2)
    batch = _pooled.Batch(rows, rows[:, 0], [], weights)
    monkeypatch.setattr(_processors, "_TINY", rows.size)
    batch.fit(_Trees(max_iter=3))
    monkeypatch.setattr(_processors, "_TINY", rows.size - 1)
    batch.fit(_Trees(max_iter=3))
    assert _TAUGHT == [1, 3]


def test_other_models_keep_their_threads():
    _regression(_Ridge())
    assert _USED == [3, 3]


def test_the_last_step_of_a_pipeline_counts():
    rows = np.arange(60.0).reshape(-1, 2)
    model = pipeline.make_pipeline(
        preprocessing.StandardScaler(), _Trees(max_iter=3)
    ).fit(rows, rows[:, 0])
    _forest_steps.predict(model, rows)
    assert _USED == [1]


def test_large_tables_keep_every_thread(monkeypatch):
    rows = np.arange(60.0).reshape(-1, 2)
    model = _Trees(max_iter=3).fit(rows, rows[:, 0])
    monkeypatch.setattr(_processors, "_CELLS", rows.size)
    _forest_steps.predict(model, rows)
    _forest_steps.predict(model, rows[1:])
    assert _USED == [3, 1]


def test_the_number_of_threads_does_not_change_a_prediction():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(500, 4))
    model = _Trees(max_iter=20).fit(rows, rows[:, 0] * rows[:, 1])
    np.testing.assert_array_equal(
        _forest_steps.predict(model, rows), model.predict(rows)
    )
    assert _USED == [1, 3]


def test_a_classifier_of_directions_uses_one_thread():
    data = _daily()
    data["y"] = np.where(data["y"] % 7 > 2, "up", "down")
    forecast.fit_classification(
        data,
        classes=("down", "up"),
        horizon=2,
        estimator=_Classes(max_iter=3, min_samples_leaf=5),
    ).predict_proba()
    assert set(_USED) == set(_TAUGHT) == {1}


def test_stacked_quantiles_use_one_thread(monkeypatch):
    monkeypatch.setattr(
        _pooled_quantiles.ensemble, "HistGradientBoostingRegressor", _Trees
    )
    rng = np.random.default_rng(0)
    points = rng.normal(size=(60, 2, 1))
    model = _pooled_quantiles.PooledQuantiles((0.1, 0.9))
    model.fit(points, np.zeros(60), points[:, 0, 0], None)
    model.predict(points, np.zeros(60))
    assert _USED == [1, 1]


@pytest.mark.parametrize("classes", [False, True])
def test_a_table_uses_one_thread(classes):
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"size": rng.normal(size=80)})
    rows["answer"] = rows["size"] + rng.normal(size=80)
    if classes:
        rows["answer"] = np.where(rows["answer"] > 0, "yes", "no")
    trees = (_Classes if classes else _Trees)(max_iter=3)
    model = tables.TablePredictor("answer").fit(
        rows, {"trees": trees}, folds=2, n_jobs=1
    )
    _USED.clear()
    model.predict(rows)
    assert set(_USED) == {1}


def test_a_survival_forecast_uses_one_thread():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"size": rng.normal(size=120)})
    rows["days"] = rng.integers(1, 30, 120)
    rows["ended"] = rng.random(120) < 0.7
    model = survival.SurvivalPredictor("days", "ended").fit(
        rows, {"trees": _Classes(max_iter=3)}, folds=2, n_jobs=1
    )
    _USED.clear()
    model.predict_chances(rows, [10])
    assert set(_USED) == {1}


def test_effects_use_one_thread():
    rows = pd.DataFrame(np.arange(80.0).reshape(-1, 2), columns=["a", "b"])
    trees = _Trees(max_iter=3).fit(rows, rows["a"])
    robust = _uplift_learners.Robust(trees)
    robust.model_ = trees
    robust.predict(rows)
    cross = _uplift_learners.Cross()
    cross.models_ = [trees, trees]
    cross.chance_ = dummy.DummyClassifier().fit(rows, rows["a"] > 40)
    cross.predict(rows)
    single = _uplift_learners.Single()
    single.model_ = _Trees(max_iter=3).fit(rows.assign(treatment=0), rows["a"])
    single.predict(rows)
    assert _USED == [1] * 5


def test_recommendations_use_one_thread():
    rows = np.arange(80.0).reshape(-1, 2)
    trees = _Classes(max_iter=3).fit(rows, rows[:, 0] > 40)
    # pylint: disable-next=protected-access
    _chances._Mix(np.arange(2), [trees]).chances(rows)
    assert _USED == [1]
