# SPDX-License-Identifier: SUL-1.0
"""Confirms Dask random forest training and portable predictions."""

import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _distributed_matrix
from falak_ml.forecast.distributed import load_distributed
from falak_ml.forecast.distributed_preprocessing import (
    preprocess_distributed,
)
from falak_ml.forecast.pooled import distributed_model


@pytest.fixture(name="client", scope="module")
def _client():
    """Trains on two networked processes with one thread each."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.dataframe")
    with distributed.LocalCluster(
        host="127.0.0.1",
        processes=True,
        n_workers=2,
        threads_per_worker=1,
        dashboard_address="127.0.0.1:0",
        scheduler_kwargs={"dashboard": False},
        memory_limit=0,
    ) as cluster:
        with distributed.Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(2, timeout=30)
            yield client


def _forest(engine, count=5, **kwargs):
    params = dict(n_estimators=count, max_depth=3, random_state=3)
    if engine == "xgboost":
        pytest.importorskip("xgboost", minversion="3")
        module = pytest.importorskip("xgboost.dask")
        # XGBoost 3.5 announces the removal of this estimator.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", ".*deprecated", FutureWarning)
            return module.DaskXGBRFRegressor(**(params | kwargs))
    module = pytest.importorskip("lightgbm.dask")
    return module.DaskLGBMRegressor(
        boosting_type="rf",
        subsample=0.8,
        min_child_samples=2,
        verbosity=-1,
        **(params | {"subsample_freq": 1} | kwargs),
    )


def _model(client, estimator, **options):
    return distributed_model(
        client,
        lags=[1],
        windows=[],
        ewm=[],
        calendar=False,
        partitions=2,
        estimator=estimator,
        **options,
    )


def _panel():
    dates = pd.date_range("2025-01-01", periods=80)
    rng = np.random.default_rng(7)
    rows = pd.DataFrame(
        dict(
            unique_id=np.repeat(["a", "b", "c", "d"], len(dates)),
            ds=np.tile(dates, 4),
            y=12 + np.sin(np.arange(320) / 4) + rng.normal(0, 0.3, 320),
            weight=rng.uniform(0.25, 1, 320),
        )
    )
    return rows[rows.ds < dates[60]].copy(), rows[rows.ds >= dates[60]].copy()


def _capture(monkeypatch, engine):
    """Keeps each original native model as an independent prediction oracle."""
    predict = []
    train = _distributed_matrix._fit  # pylint: disable=protected-access

    def capture(model, arrays, parts, baseline, *, weighted=False):
        result = train(model, arrays, parts, baseline, weighted=weighted)
        if engine == "lightgbm":
            booster = model.to_local().booster_
            assert booster.dump_model()["average_output"]
            predict.append(
                lambda x: booster.predict(x, num_threads=1) + (baseline or 0)
            )
        else:
            assert type(model).__name__ == "DaskXGBRFRegressor"
            booster = model.get_booster()
            assert booster.num_boosted_rounds() == 1
            predict.append(booster.inplace_predict)
        return result

    monkeypatch.setattr(_distributed_matrix, "_fit", capture)
    return predict


def _manual(frame, predictors):
    latest = frame.groupby("unique_id")["y"].last().to_numpy()
    values = []
    for _ in range(3):
        latest = sum(predict(latest[:, None]) for predict in predictors)
        values.append(latest)
    return np.column_stack(values).ravel()


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost"])
def test_weighted_recursive_refresh(client, tmp_path, monkeypatch, engine):
    """A second forest must leave the first forest's normalization intact."""
    data, extra = _panel()
    model = _model(client, _forest(engine))
    native = _capture(monkeypatch, engine)
    with preprocess_distributed(
        data, model, horizon=3, sample_weight="weight"
    ) as prepared:
        fitted = prepared.fit()
    assert fitted.n_trees == 5
    before = fitted.predict()
    np.testing.assert_allclose(
        before.prediction, _manual(data, native), rtol=1e-6
    )
    path = tmp_path / "first.zip"
    fitted.save(path)
    restored = load_distributed(path)
    pd.testing.assert_frame_equal(before, restored.predict())
    extended = restored.refresh(
        extra, _model(client, _forest(engine, 3)), sample_weight="weight"
    )
    assert extended.n_trees == 8
    pd.testing.assert_frame_equal(before, restored.predict())
    np.testing.assert_allclose(
        extended.predict().prediction, _manual(extra, native), rtol=1e-6
    )
    path = tmp_path / "second.zip"
    extended.save(path)
    pd.testing.assert_frame_equal(
        extended.predict(), load_distributed(path).predict()
    )


@pytest.mark.parametrize("engine", ["lightgbm", "xgboost"])
def test_reuse_sparse_partitioned_features(client, tmp_path, engine):
    """Trains two candidates per lead on the same released, transformed rows."""
    dd = pytest.importorskip("dask.dataframe")
    data, _ = _panel()
    data["available_at"] = data.ds
    data.loc[12, "available_at"] += pd.Timedelta(days=4)
    model = _model(
        client, _forest(engine), strategy="direct", log1p=True, scale=True
    )
    with preprocess_distributed(
        dd.from_pandas(data, npartitions=4), model, horizon=(1, 3)
    ) as features:
        rows = features.training_rows
        assert rows[0] < 4 * 59
        first = features.fit()
        second = features.fit(_forest(engine, 3))
    assert first.training_rows == second.training_rows == rows
    assert first.n_trees == 10
    assert second.n_trees == 6
    path = tmp_path / "sparse.zip"
    second.save(path)
    actual = load_distributed(path).predict()
    assert len(actual) == 8
    pd.testing.assert_frame_equal(second.predict(), actual)


def test_require_sampling(client):
    data, _ = _panel()
    model = _model(client, _forest("lightgbm", subsample_freq=0))
    with pytest.raises(ValueError, match="row or feature sampling"):
        with preprocess_distributed(data, model) as prepared:
            prepared.fit()


@pytest.mark.parametrize("bad", [{"colsample_bynode": 0}, {"reg_lambda": -1}])
def test_check_xgb_sampling(client, bad):
    data, _ = _panel()
    with pytest.raises(ValueError, match="Invalid XGBoost RF"):
        model = _model(client, _forest("xgboost", **bad))
        with preprocess_distributed(data, model) as prepared:
            prepared.fit()
