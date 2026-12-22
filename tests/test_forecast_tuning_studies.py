# SPDX-License-Identifier: SUL-1.0
"""Stored Optuna studies across sessions."""

import gc
import sqlite3
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from falak_ml import forecast


def _data():
    return pd.DataFrame(
        {
            "unique_id": "shop",
            "ds": pd.date_range("2025-01-01", periods=70),
            "y": np.arange(70, dtype=float),
        }
    )


def _mean(trial):
    return forecast.regression(
        DummyRegressor(
            strategy=trial.suggest_categorical("mode", ["mean", "median"])
        ),
        lags=(1,),
        calendar=False,
        windows=(),
        scale=False,
        ewm=(),
    )


def _tune(data, **kwargs):
    options = dict(horizon=2, windows=2, holdout=2, trials=2, suggest=_mean)
    return forecast.tune(data, **{**options, **kwargs})


def test_sqlite_resume(tmp_path):
    """Stored parameters survive a new connection and holdout suffix."""
    optuna = pytest.importorskip("optuna")
    storage = f"sqlite:///{tmp_path}/trials.db"
    seeds = []
    reports = []

    def sampler(family, seed):
        seeds.append((family, seed))
        return optuna.samplers.RandomSampler(seed=seed)

    options = dict(
        storage=storage,
        study_name="shop",
        sampler_factory=sampler,
        seed=9,
        on_trial=lambda name, _, record: reports.append((name, record.number)),
    )
    data = _data()
    first = _tune(data, **options)
    with pytest.raises(optuna.exceptions.DuplicatedStudyError):
        _tune(data, **options)
    data.loc[data.index[-4:], "y"] += 1000
    second = _tune(data, **options, resume=True)
    assert seeds == [(None, 9), (None, 11)]
    assert reports == [("trial-1", 0), ("trial-2", 1), ("trial-2", 2)]
    assert len(second.validation) == 2
    assert second.parameters["trial-1"] == first.best_params
    assert second.holdout["mae"].item() > first.holdout["mae"].item()
    database = optuna.storages.RDBStorage(storage)
    study = optuna.load_study(study_name="shop", storage=database)
    assert len(study.trials) == 3
    assert study.best_value == second.validation["mae"].min()
    database.engine.dispose()


def test_sqlite_file_is_free_after_the_search(tmp_path, monkeypatch):
    """An open connection locks the file on Windows and warns on 3.13."""
    pytest.importorskip("optuna")
    connections = []
    connect = sqlite3.dbapi2.connect

    def record(*args, **kwargs):
        connections.append(connect(*args, **kwargs))
        return connections[-1]

    monkeypatch.setattr(sqlite3.dbapi2, "connect", record)
    storage = f"sqlite:///{tmp_path}/trials.db"
    for resume in (False, True):
        _tune(_data(), storage=storage, study_name="shop", resume=resume)
    assert connections
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_sqlite_in_memory():
    """A database without a file needs its connection for the whole search."""
    pytest.importorskip("optuna")
    with warnings.catch_warnings():
        # Python 3.13 warns when it collects this connection.
        warnings.simplefilter("ignore", ResourceWarning)
        result = _tune(_data(), storage="sqlite://", study_name="shop")
        gc.collect()
    assert len(result.validation) == 2


def test_resume_families_predictor():
    """Refit the returning winners with current calibration and history."""
    optuna = pytest.importorskip("optuna")
    storage = optuna.storages.InMemoryStorage()
    search = forecast.auto_search(
        ("ridge", "extra_trees"), differences=False, sampler="tpe"
    )
    options = dict(
        windows=2,
        calibration_windows=2,
        suggest=search,
        trials=2,
        study_name="sales",
        storage=storage,
    )
    data = _data()
    first = forecast.tune_predictor(data, forecast.Predictor(2), **options)
    data.loc[data.index[-4:], "y"] += 500
    second = forecast.tune_predictor(
        data, forecast.Predictor(2), **options, resume=True
    )
    assert first.parameters == second.parameters
    pd.testing.assert_frame_equal(first.validation, second.validation)
    for family in search.names:
        study = optuna.load_study(
            study_name=f"sales::{family}", storage=storage
        )
        assert len(study.trials) == 1
        assert study.best_params["model"] == family
    with pytest.raises(ValueError, match="incompatible"):
        forecast.tune_predictor(
            data,
            forecast.Predictor(2, horizon_weight=(1, 2)),
            **options,
            resume=True,
        )


def test_reject_changes_before_sampling():
    """A study cannot pool results across incompatible validation problems."""
    optuna = pytest.importorskip("optuna")
    storage = optuna.storages.InMemoryStorage()
    options = dict(storage=storage, study_name="demand", resume=True)
    data = _data()
    _tune(data, **options)
    for changes in (
        {"metric": "smape"},
        {"seed": 2},
        {"step": 1},
        {"windows": 1},
        {"loss": lambda rows, **_: rows["actual"].mean()},
    ):
        with pytest.raises(ValueError, match="incompatible"):
            _tune(data, **options, **changes)
    with pytest.raises(ValueError, match="incompatible"):
        _tune(data.assign(y=data.y * 10), **options)
    study = optuna.load_study(study_name="demand", storage=storage)
    assert len(study.trials) == 2
    study.enqueue_trial({"mode": "median"})
    with pytest.raises(ValueError, match="queued"):
        _tune(data, **options)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"resume": 1}, "boolean"),
        ({"resume": True}, "both storage"),
        ({"study_name": "x"}, "both storage"),
        ({"storage": " ", "study_name": "x"}, "both storage"),
        (
            {
                "storage": "sqlite://",
                "study_name": "x",
                "suggest": None,
                "trials": 10,
            },
            "Optuna-backed",
        ),
    ],
)
def test_invalid_options(options, error):
    with pytest.raises(ValueError, match=error):
        _tune(_data(), **options)


@pytest.mark.parametrize(
    ("direction", "match"),
    [("minimize", "incompatible"), ("maximize", "minimizing")],
)
def test_reject_foreign_study(direction, match):
    optuna = pytest.importorskip("optuna")
    storage = optuna.storages.InMemoryStorage()
    study = optuna.create_study(
        direction=direction, storage=storage, study_name="external"
    )
    with pytest.raises(ValueError, match=match):
        _tune(_data(), resume=True, study_name="external", storage=storage)
    assert not study.trials
    assert not study.user_attrs


def test_changed_closure():
    """Source is identical but a changed closure makes the score differ."""
    optuna = pytest.importorskip("optuna")
    weight = 1.0

    def loss(rows, **_):
        return weight * rows["actual"].mean()

    settings = dict(
        storage=optuna.storages.InMemoryStorage(),
        study_name="weighted",
        resume=True,
        loss=loss,
    )
    _tune(_data(), **settings)
    weight = 2.0
    with pytest.raises(ValueError, match="reproduce"):
        _tune(_data(), **settings)


def test_overlapping_known_covariates():
    """A validation path may cross the cutoff for overlapping windows."""
    optuna = pytest.importorskip("optuna")
    data = _data().assign(ad=1.0, known_at=pd.Timestamp("2024-01-01"))
    options = dict(
        known=("ad",),
        step=1,
        storage=optuna.storages.InMemoryStorage(),
        study_name="ads",
        resume=True,
    )
    _tune(data, **options)
    data.loc[data.index[-3], "ad"] = 2.0
    with pytest.raises(ValueError, match="incompatible"):
        _tune(data, **options)
