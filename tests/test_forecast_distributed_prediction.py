# SPDX-License-Identifier: SUL-1.0
"""Checks mixed, independently dated series on real Dask worker processes."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed import (
    fit_distributed,
    load_distributed,
)
from falak_ml.forecast.distributed_lags import distributed_lag_model
from falak_ml.forecast.distributed_prediction import (
    predict_distributed_frame,
)


@pytest.fixture(name="client", scope="module")
def _client():
    """Starts two worker processes with a private scheduler."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.dataframe")
    pytest.importorskip("lightgbm.dask")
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


def _rows(key, periods, size):
    ds = pd.date_range("2025-01-01", periods=periods)
    t = np.arange(len(ds))
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": ds,
            "size": size,
            "available_at": ds,
            "known_at": ds - pd.Timedelta(days=5),
            "promo": t % 3,
            "y": size * (5 + t + np.sin(t)),
        }
    )


def _split():
    frames = [
        _rows("a", 39, 10),
        _rows("z", 41, 20),
        _rows("b", 39, 80),
        _rows("c", 43, 15),
    ]
    history = pd.concat([f.iloc[:-3] for f in frames], ignore_index=True)
    future = pd.concat([f.iloc[-3:] for f in frames], ignore_index=True)
    return history, future.drop(columns=["size", "y", "available_at"])


def _dask(rows):
    dd = pytest.importorskip("dask.dataframe")
    return dd.from_pandas(
        rows.sample(frac=1.0, random_state=3), npartitions=3, sort=False
    )


def _model(client, **kwargs):
    lib = pytest.importorskip("lightgbm.dask")
    estimator = lib.DaskLGBMRegressor(
        n_estimators=2, num_leaves=3, min_child_samples=3, verbosity=-1
    )
    return distributed_lag_model(
        client, estimator=estimator, partitions=2, **kwargs
    )


@pytest.fixture(name="fitted", scope="module")
def _fitted(client):
    train = pd.concat([_rows("a", 36, 10), _rows("z", 36, 20)])
    model = _model(
        client, strategy="direct", scale=True, differences=1, log1p=True
    )
    return fit_distributed(
        train,
        model,
        static=["size"],
        known=["promo"],
        horizon=(1, 3),
    )


def test_worker_forecasts_match_per_series_models(client, fitted):
    history, future = _split()
    origin = fitted.origin
    local = fitted.to_local()
    expected = []
    for key, group in history.groupby("unique_id"):
        if key in ("a", "z"):
            state = local.subset([key]).replace_history(group)
        else:
            state = local.transfer(group)
        expected.append(state.predict(future=future[future.unique_id == key]))
    forecast = predict_distributed_frame(
        _dask(history), fitted, future=_dask(future)
    )
    assert forecast.npartitions == 2
    result = client.compute(forecast).result()
    pd.testing.assert_frame_equal(
        result, pd.concat(expected, ignore_index=True), check_dtype=False
    )
    assert result.horizon.tolist() == [1, 3] * 4
    assert result.origin.nunique() == 3
    assert fitted.origin == origin


def test_recursive_prediction_from_new_ids_after_load(client, tmp_path):
    history, _ = _split()
    training = history[history.unique_id == "a"][["unique_id", "ds", "y"]]
    fitted = fit_distributed(training, _model(client))
    path = tmp_path / "saved"
    fitted.save(path)
    data = history[history.unique_id.isin(["b", "c"])][training.columns]
    with pytest.raises(ValueError, match="client"):
        predict_distributed_frame(_dask(data), load_distributed(path))
    loaded = load_distributed(path, client=client)
    options = dict(
        before_predict=lambda frame: frame.copy(),
        after_predict=lambda values: values + 5,
    )
    expected = [
        fitted.to_local().transfer(rows).predict(4, **options)
        for _, rows in data.groupby("unique_id")
    ]
    output = predict_distributed_frame(_dask(data), loaded, 4, **options)
    pd.testing.assert_frame_equal(
        client.compute(output).result(),
        pd.concat(expected, ignore_index=True),
        check_dtype=False,
    )


@pytest.mark.parametrize(
    "problem",
    ["target", "feature", "duplicate", "static", "before_fit"],
)
def test_rejects_invalid_individual_history(client, fitted, problem):
    history, future = _split()
    last = history[history.unique_id == "a"].index[-1]
    if problem == "target":
        history.loc[last, "available_at"] = fitted.origin
    elif problem == "feature":
        future.loc[future.unique_id == "b", "known_at"] = fitted.origin
    elif problem == "duplicate":
        history = pd.concat([history, history.iloc[[last]]])
    elif problem == "static":
        history.loc[history.unique_id == "z", "size"] = 999
    else:
        history = history.drop(last)
    with pytest.raises(ValueError):
        result = predict_distributed_frame(
            _dask(history), fitted, future=_dask(future)
        )
        client.compute(result).result()


def test_validates_inputs_before_submission(fitted):
    history, future = _split()
    with pytest.raises(TypeError, match="Dask"):
        predict_distributed_frame(history, fitted, future=_dask(future))
    with pytest.raises(ValueError, match="future"):
        predict_distributed_frame(_dask(history), fitted)
    with pytest.raises(ValueError, match="reserved"):
        predict_distributed_frame(
            _dask(history), fitted.subset(["z"]), future=_dask(future)
        )
    with pytest.raises(ValueError, match="IDs"):
        predict_distributed_frame(
            _dask(history), fitted, future=_dask(future.head(3))
        )
