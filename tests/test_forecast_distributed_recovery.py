# SPDX-License-Identifier: SUL-1.0
"""Tests distributed search interruption, final fit recovery and deployment."""

import time
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import distributed_tuning as search
from falak_ml.forecast.distributed import (
    fit_distributed,
    load_distributed,
)
from falak_ml.forecast.pooled import distributed_model


@pytest.fixture(name="cluster", scope="module")
def _cluster():
    """Exercises actual workers and permits reconnecting with a new client."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.dataframe")
    pytest.importorskip("lightgbm.dask")
    with distributed.LocalCluster(
        host="127.0.0.1",
        processes=True,
        n_workers=1,
        threads_per_worker=1,
        dashboard_address="127.0.0.1:0",
        scheduler_kwargs={"dashboard": False},
        memory_limit=0,
    ) as cluster:
        yield cluster


@pytest.fixture(name="client")
def _client(cluster):
    distributed = pytest.importorskip("distributed")
    with distributed.Client(cluster, set_as_default=False) as client:
        client.wait_for_workers(1, timeout=30)
        yield client


def _table():
    dates = pd.date_range("2024-06-01", periods=36)
    data = pd.DataFrame(
        dict(
            unique_id=np.repeat(["a", "b"], len(dates)),
            ds=np.tile(dates, 2),
            known_at=dates[0] - pd.Timedelta(10, "D"),
            promo=np.arange(72) % 4,
            y=np.random.default_rng(3).uniform(2, 90, 72),
        )
    )
    data["available_at"] = data.ds
    return data


def _model(client, trees=2, *, xgboost=False):
    if xgboost:
        pytest.importorskip("xgboost", minversion="3")
        module = pytest.importorskip("xgboost.dask")
        estimator = module.DaskXGBRegressor(
            n_estimators=trees, random_state=5, max_depth=2, n_jobs=1
        )
    else:
        module = pytest.importorskip("lightgbm.dask")
        estimator = module.DaskLGBMRegressor(
            n_estimators=trees, min_child_samples=2, verbosity=-1
        )
    return distributed_model(
        client,
        lags=[1, 2],
        windows=[3],
        ewm=[0.5],
        partitions=1,
        scale=True,
        log1p=True,
        differences=(1, 2),
        calendar=False,
        estimator=estimator,
    )


def _run(directory, models, data=None, **kwargs):
    options = dict(horizon=2, windows=1, holdout=1, fit_best=True)
    return search.tune_distributed(
        _table() if data is None else data,
        models,
        checkpoint_dir=directory,
        **(options | kwargs),
    )


def test_failed_search_then_final_fit_retry(cluster, client, tmp_path):
    """Restarts after a failed comparison and an interrupted deployment fit."""
    models = {"small": _model(client, 1), "large": _model(client, 3)}
    model_type = type(models["small"])
    predict = model_type.__call__

    def interrupt(model, *args, **kwargs):
        if any(tmp_path.glob("*.fvpred")):
            raise RuntimeError("worker stopped")
        return predict(model, *args, **kwargs)

    with mock.patch.object(model_type, "__call__", interrupt):
        with pytest.raises(RuntimeError, match="worker stopped"):
            _run(tmp_path, models)
    assert len(list(tmp_path.glob("*.fvpred"))) == 1

    with (
        mock.patch.object(
            search, "fit_distributed", side_effect=RuntimeError("fit stopped")
        ),
        mock.patch.object(
            model_type,
            "_fit_predict",
            autospec=True,
            side_effect=model_type._fit_predict,  # pylint: disable=protected-access
        ) as folds,
    ):
        with pytest.raises(RuntimeError, match="fit stopped"):
            _run(tmp_path, models)
        assert folds.call_count == 2
    assert len(list(tmp_path.glob("*.fvpred"))) == 3
    assert not any(tmp_path.glob("*.fvmodel"))

    distributed = pytest.importorskip("distributed")
    with mock.patch.object(model_type, "__call__", side_effect=AssertionError):
        first = _run(tmp_path, models)
        expected = first.fitted.predict()
        assert first.model_path.is_file()
        with distributed.Client(cluster, set_as_default=False) as fresh:
            again = {"small": _model(fresh, 1), "large": _model(fresh, 3)}
            with mock.patch.object(
                search, "fit_distributed", side_effect=AssertionError
            ):
                recovered = _run(tmp_path, again)
            assert recovered.model_path == first.model_path
            assert recovered.best[first.best_model] is again[first.best_model]
            pd.testing.assert_frame_equal(
                recovered.validation, first.validation
            )
            pd.testing.assert_frame_equal(recovered.holdout, first.holdout)
            pd.testing.assert_frame_equal(recovered.fitted.predict(), expected)
    offline = load_distributed(first.model_path)
    pd.testing.assert_frame_equal(offline.predict(), expected)


def test_forecasts_from_other_workers_are_not_saved(cluster, client, tmp_path):
    """A second worker joins in the validation fold and leaves at the end."""
    models = {"model": _model(client)}
    model_type = type(models["model"])
    predict = model_type.__call__

    def join(model, *args, **kwargs):
        forecasts = predict(model, *args, **kwargs)
        cluster.scale(2)
        client.wait_for_workers(2, timeout=30)
        return forecasts

    try:
        with mock.patch.object(model_type, "__call__", join):
            other = _run(tmp_path, models)
    finally:
        cluster.scale(1)
        while len(client.nthreads()) > 1:
            time.sleep(0.05)
    assert other.model_path.is_file()
    assert not any(tmp_path.glob("*.fvpred"))
    # The model file belongs to the result. A later search trains its own.
    again = _run(tmp_path, models)
    assert again.model_path != other.model_path
    assert _run(tmp_path, models).model_path == again.model_path


@pytest.mark.parametrize("xgboost", [False, True])
def test_matches_explicit_fit_with_known_values(client, tmp_path, xgboost):
    model = _model(client, xgboost=xgboost)
    data = _table()
    explicit = fit_distributed(
        data.groupby("unique_id").tail(24), model, horizon=2, known=["promo"]
    )
    future = explicit.make_future_dataframe().assign(
        promo=1.0, known_at=data.ds.max()
    )
    expected = explicit.predict(future=future)
    result = _run(
        tmp_path, {"model": model}, data, known=["promo"], max_history=24
    )
    pd.testing.assert_frame_equal(
        result.fitted.predict(future=future), expected
    )
    offline = load_distributed(result.model_path)
    pd.testing.assert_frame_equal(offline.predict(future=future), expected)


def test_corrected_actual_and_corrupted_or_swapped_winner(client, tmp_path):
    models = {"model": _model(client)}
    data = _table()
    first = _run(tmp_path, models)
    data.loc[data.ds == data.ds.max(), "y"] += 400
    with mock.patch.object(
        type(models["model"]), "__call__", side_effect=AssertionError
    ):
        updated = _run(tmp_path, models, data)
        assert updated.model_path != first.model_path
        assert not updated.holdout.equals(first.holdout)
        first.model_path.write_bytes(updated.model_path.read_bytes())
        updated.model_path.write_bytes(b"bad")
        with mock.patch.object(
            search, "fit_distributed", wraps=fit_distributed
        ) as fit:
            recovered = _run(tmp_path, models)
            repaired = _run(tmp_path, models, data)
            assert fit.call_count == 2
    for before, after in [(first, recovered), (updated, repaired)]:
        offline = load_distributed(after.model_path)
        pd.testing.assert_frame_equal(
            before.fitted.predict(), offline.predict()
        )


def test_opt_in_and_late_final_label(client, tmp_path):
    models = {"model": _model(client)}
    data = _table()
    data.loc[data.ds == data.ds.max(), "available_at"] += pd.Timedelta(1, "D")
    with pytest.raises(ValueError, match="fit_best must"):
        _run(tmp_path, models, data, fit_best="yes")
    scores = _run(tmp_path, models, data, fit_best=False)
    assert scores.fitted is scores.model_path is None
    with pytest.raises(ValueError, match="strictly before"):
        _run(tmp_path, models, data)
    assert not any(tmp_path.glob("*.fvmodel"))
