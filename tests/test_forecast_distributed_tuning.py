# SPDX-License-Identifier: SUL-1.0
"""Tests distributed checkpoint isolation, recovery and score recomputation."""

import hashlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed_tuning import tune_distributed
from falak_ml.forecast.pooled import distributed_model
from falak_ml.forecast.tuning import grid


def _client(address="tcp://worker"):
    """Supplies cluster metadata without starting a worker for each retry."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.dataframe")
    pytest.importorskip("dask.array")
    pytest.importorskip("lightgbm.dask")
    client = mock.Mock(spec=distributed.Client)
    client.status = "running"
    client.asynchronous = False
    client.nthreads.return_value = {address: 2}
    return client


@pytest.fixture(name="calls")
def _calls(monkeypatch):
    observed = []

    def predict(model, history, future, *, freq):
        assert model.client.status == "running"
        observed.append((future.attrs["forecast_origin"], freq))
        return future[["unique_id", "ds"]].assign(prediction=history.y.mean())

    monkeypatch.setattr(type(distributed_model(_client())), "__call__", predict)
    return observed


def _data():
    dates = pd.date_range("2025-01-01", periods=20)
    return pd.DataFrame({"ds": dates, "y": np.arange(20.0)})


def _search(directory, *, data=None, models=None, **options):
    if models is None:
        models = {"test": distributed_model(_client())}
    return tune_distributed(
        _data() if data is None else data,
        models,
        checkpoint_dir=directory,
        horizon=1,
        windows=2,
        holdout=1,
        **options,
    )


def test_reconnect_preserves_original_grid(calls, tmp_path):
    candidates = grid(
        lambda lags: distributed_model(_client(), lags=lags),
        lags=[(1,), (2,)],
    )
    result = _search(tmp_path, models=candidates)
    assert result.best[result.best_model] is candidates[result.best_model]
    assert result.best_params == {"lags": (1,)}
    assert result.parameters == candidates.settings()
    assert len(calls) == 5
    client = _client("tcp://different")
    renamed = distributed_model(client, lags=(1,))
    replay = _search(tmp_path, models={"renamed": renamed})
    assert replay.best == {"renamed": renamed}
    assert not replay.parameters
    assert len(calls) == 5
    client.nthreads.return_value = {"tcp://different": 4}
    _search(tmp_path, models={"renamed": renamed})
    assert len(calls) == 8


def test_configuration_invalidates_forecasts(calls, tmp_path):
    module = pytest.importorskip("lightgbm.dask")
    cases = [(1, False), (2, False), (2, True)]
    for index, (trees, mix) in enumerate(cases, start=1):
        template = module.DaskLGBMRegressor(
            n_estimators=trees, monotone_constraints=[0] * 6
        )
        candidate = distributed_model(
            _client(), estimator=template, calendar=False, mix_rows=mix
        )
        _search(tmp_path, models={"same name": candidate})
        assert len(calls) == 3 * index


def test_strategy_has_independent_search_records(calls, tmp_path):
    for strategy in ("recursive", "direct", "direct"):
        candidate = distributed_model(_client(), strategy=strategy)
        _search(tmp_path, models={"same name": candidate})
    assert len(calls) == 6


def test_uncached_outcomes_and_releases(calls, tmp_path):
    data = _data()
    data["available_at"] = data.ds
    data.loc[18, "available_at"] = pd.Timestamp("2030-01-01")
    first = _search(tmp_path, data=data)
    assert len(calls) == 3
    data.loc[18:, "y"] = 50000
    corrected = _search(tmp_path, data=data)
    assert len(calls) == 3
    pd.testing.assert_frame_equal(first.validation, corrected.validation)
    assert corrected.holdout.mae.iloc[0] > 40000
    data.loc[18, "available_at"] = data.ds.iloc[18]
    _search(tmp_path, data=data)
    assert len(calls) == 4
    assert calls[-1][0] == data.ds.iloc[-1]
    data.loc[0, "y"] = -300
    _search(tmp_path, data=data)
    assert len(calls) == 7


def test_future_feature_checks_precede_lookup(calls, tmp_path):
    data = _data()
    data["promo"] = 1.0
    data["known_at"] = pd.Timestamp("2024-01-01")
    _search(tmp_path, data=data, known=["promo"])
    data.loc[19, "promo"] = 2.0
    _search(tmp_path, data=data, known=["promo"])
    assert len(calls) == 4
    data.loc[19, "known_at"] = data.ds.iloc[19]
    with pytest.raises(ValueError, match="known"):
        _search(tmp_path, data=data, known=["promo"])
    assert len(calls) == 4


@pytest.mark.parametrize("failure", ["truncated", "oversized", "digest", "nan"])
def test_recovery_checks_every_record(failure, calls, tmp_path):
    first = _search(tmp_path)
    record = next(tmp_path.glob("*.fvpred"))
    raw = record.read_bytes()
    assert len(raw) == 40
    invalid = np.asarray([np.nan], dtype="<f8").tobytes()
    digest = hashlib.sha256(bytes.fromhex(record.stem) + invalid).digest()
    record.write_bytes(
        {
            "truncated": raw[:-1],
            "oversized": raw + b"extra",
            "digest": bytes(40),
            "nan": digest + invalid,
        }[failure]
    )
    recovered = _search(tmp_path)
    assert len(calls) == 4
    assert record.read_bytes() == raw
    pd.testing.assert_frame_equal(first.predictions, recovered.predictions)


def test_unsupported_candidates(tmp_path):
    client = _client()
    module = pytest.importorskip("lightgbm.dask")
    with pytest.raises(ValueError, match="time_limit"):
        _search(tmp_path, time_limit=1)
    with pytest.raises(TypeError, match="distributed_model"):
        _search(tmp_path, models={"other": float})
    with pytest.raises(TypeError, match="DaskLGBMRegressor"):
        _search(
            tmp_path, models={"bad": distributed_model(client, estimator=1)}
        )
    for settings in ({"objective": abs}, {"learning_rate": np.inf}):
        template = module.DaskLGBMRegressor(**settings)
        with pytest.raises(ValueError):
            _search(
                tmp_path,
                models={"bad": distributed_model(client, estimator=template)},
            )
    assert not list(tmp_path.iterdir())
