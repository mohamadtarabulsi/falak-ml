# SPDX-License-Identifier: SUL-1.0
"""Checks rolling forecasts without gathering Dask panel histories."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _distributed_folds as folds
from falak_ml.forecast import _distributed_history
from falak_ml.forecast.distributed_cv import distributed_backtest
from falak_ml.forecast.distributed_frame_cv import (
    distributed_backtest_frame,
)
from falak_ml.forecast.distributed_frame_tuning import (
    tune_distributed_frame,
)
from falak_ml.forecast.pooled import distributed_model
from falak_ml.forecast.scoring import scores


@pytest.fixture(name="client", scope="module")
def _client():
    """Uses a non-default client so the library must route work explicitly."""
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


def _config(client):
    """Makes one shallow tree with a known feature effect."""
    lightgbm = pytest.importorskip("lightgbm.dask")
    return distributed_model(
        client,
        lags=[1, 2],
        windows=[3],
        ewm=[],
        calendar=False,
        partitions=2,
        estimator=lightgbm.DaskLGBMRegressor(
            n_estimators=1,
            min_child_samples=3,
            num_leaves=2,
            verbosity=-1,
            learning_rate=0.5,
        ),
    )


def _table(frame):
    """Splits each complete series across partitions and mixes the IDs."""
    dd = pytest.importorskip("dask.dataframe")
    shuffled = frame.sample(frac=1, random_state=42).reset_index(drop=True)
    return dd.from_pandas(shuffled, npartitions=5, sort=False)


def _guard(function):
    """Fails if a training partition is retrieved through a client API."""

    def checked(*args, **kwargs):
        result = function(*args, **kwargs)
        for value in result if isinstance(result, (list, tuple)) else [result]:
            assert not isinstance(value, pd.DataFrame)
        return result

    return checked


def _data():
    """Delays one series past the first origin on a balanced panel."""
    dates = pd.date_range("2025-01-01", periods=52)
    frame = pd.MultiIndex.from_product(
        [[1, 2, 11], dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    frame["promo"] = np.random.default_rng(3).integers(0, 2, len(frame))
    frame["known_at"] = dates[0] - pd.Timedelta(1, "D")
    frame["available_at"] = frame["ds"]
    frame.loc[46, "available_at"] = dates[48]
    frame["y"] = 10.0 * frame["promo"]
    frame["weight"] = np.arange(len(frame)) % 3 + 1
    return frame


def _ordered(frame):
    return frame.sort_values(
        ["model", "origin", "unique_id", "horizon"]
    ).reset_index(drop=True)


@pytest.mark.filterwarnings("ignore::falak_ml.forecast.LeakageWarning")
def test_weighted_refits_and_calibration(client, monkeypatch):
    data = _data()
    options = {
        "models": {"tree": _config(client)},
        "horizon": 2,
        "windows": 3,
        "step": 1,
        "refit": 2,
        "known": ["promo"],
        "max_history": 39,
        "sample_weight": "weight",
        "level": 0.5,
        "calibration_window": 1,
        "before_predict": lambda x: x.assign(known_promo=1 - x["known_promo"]),
        "after_predict": lambda y: y + 5,
    }
    expected = distributed_backtest(data, **options)
    future = pytest.importorskip("distributed").Future
    with monkeypatch.context() as patch:
        patch.setattr(client, "gather", _guard(client.gather))
        patch.setattr(future, "result", _guard(future.result))
        results = distributed_backtest_frame(_table(data), **options)
    actual = client.compute(results).result()
    pd.testing.assert_frame_equal(
        _ordered(actual),
        _ordered(expected),
        check_dtype=False,
        rtol=1e-6,
        atol=1e-7,
    )
    assert actual.index.is_unique
    assert actual.groupby("origin")["bridge"].min().tolist() == [2, 0, 0]
    assert actual["n_calibration"].max() == 1
    assert actual["lower"].notna().any()


def test_first_fit_ignores_all_embargoed_targets(client):
    data = _data()
    options = {
        "models": {"tree": _config(client)},
        "horizon": 2,
        "windows": 3,
        "step": 1,
        "refit": False,
        "level": None,
    }
    expected = distributed_backtest(data, **options)
    data.loc[data["ds"] >= data.loc[46, "ds"], "y"] += 1e4
    result = distributed_backtest_frame(_table(data), **options)
    actual = client.compute(result).result()
    date = actual["origin"].min()
    np.testing.assert_allclose(
        _ordered(actual[actual["origin"] == date])["prediction"],
        _ordered(expected[expected["origin"] == date])["prediction"],
    )
    assert "lower" not in actual


def test_validation(client):
    config = _config(client)
    data = _data()
    options = {"models": {"tree": config}, "horizon": 2, "windows": 1}
    with pytest.raises(ValueError, match="partition count"):
        distributed_backtest_frame(
            _table(data),
            {"a": config, "b": dataclasses.replace(config, partitions=1)},
            horizon=2,
            windows=1,
        )
    with pytest.raises(ValueError, match="calendar|regular|balanced"):
        distributed_backtest_frame(_table(data.drop(index=104)), **options)
    data.loc[50, "known_at"] = data.loc[50, "ds"]
    with pytest.raises(ValueError, match="known|available"):
        distributed_backtest_frame(_table(data), known=["promo"], **options)
    with pytest.raises(ValueError, match="after_predict"):
        distributed_backtest_frame(
            _table(data), after_predict=lambda y: y * np.nan, **options
        )


def test_training_rows_agree_across_shards(client):
    """Checks exact features, labels and weights before LightGBM binning."""
    learner = _distributed_history._learner(  # pylint: disable=protected-access
        _config(client), None
    )
    data = _data()
    parts = (data, data[data["unique_id"] != 2], data[data["unique_id"] == 2])
    shards = [
        folds.prepare(part, "D", ("promo",), 2, "weight") for part in parts
    ]
    _, schedule = folds.schedule(shards[0], 2, 3, 1)
    for origin, stop in schedule.items():
        rows = [
            folds.block(
                folds.window(shard, origin, stop, 39, True), learner
            ).rows
            for shard in shards
        ]
        np.testing.assert_array_equal(rows[0], np.vstack(rows[1:]))


def test_worker_ranking_respects_release_and_holdout(client, monkeypatch):
    """A late label and overlapping forecasts cannot choose the winner."""
    data = _data()
    dates = data["ds"].drop_duplicates()
    cutoff = dates.iat[-2]
    data.loc[49, "available_at"] = cutoff
    stronger, weaker = _config(client), _config(client)
    weaker.estimator.set_params(learning_rate=0.1)
    options = {
        "horizon": 2,
        "step": 1,
        "known": ["promo"],
        "sample_weight": "weight",
    }
    models = {"weaker": weaker, "stronger": stronger}
    frame = _table(data)
    with monkeypatch.context() as patches:
        patches.setattr(client, "gather", _guard(client.gather))
        search = tune_distributed_frame(
            frame,
            models,
            windows=2,
            holdout=1,
            metric="smape",
            direction_penalty=0.15,
            **options,
        )
    assert search.cutoff == cutoff
    all_rows = client.compute(
        distributed_backtest_frame(
            frame, models, windows=3, level=None, **options
        )
    ).result()
    released = all_rows.loc[
        (all_rows["origin"] < cutoff) & (all_rows["available_at"] < cutoff)
    ]
    expected = scores(released, direction=True, smape=True)
    expected["direction_penalty"] = 0.15
    expected["loss"] = expected["smape"] + 0.15 * expected["miss_rate"]
    expected = expected.sort_values("loss", ignore_index=True)
    assert expected["n"].eq(7).all()
    pd.testing.assert_frame_equal(
        search.validation,
        expected[search.validation.columns],
        check_dtype=False,
    )
    assert search.best_model == expected["model"].iat[0]
    assert search.best == {search.best_model: models[search.best_model]}
    assert search.best_params == {}
    assert search.predictions.npartitions == 2
    actual = client.compute(search.predictions).result()
    final = all_rows.loc[
        (all_rows["origin"] == cutoff)
        & (all_rows["model"] == search.best_model)
    ]
    pd.testing.assert_frame_equal(_ordered(actual), _ordered(final))
    assert search.holdout["n"].iat[0] == len(final)
    assert search.holdout["mae"].iat[0] == pytest.approx(
        scores(final)["mae"].iat[0]
    )


def test_worker_ranking_needs_released_labels(client):
    """An empty validation score is never interpreted as zero loss."""
    data = _data()
    data.loc[
        data["ds"] == data["ds"].max() - pd.Timedelta(1, "D"), "available_at"
    ] = data["ds"].max()
    options = {
        "data": _table(data),
        "models": {"tree": _config(client)},
        "horizon": 1,
        "windows": 1,
        "known": ["promo"],
    }
    with pytest.raises(ValueError, match="holdout"):
        tune_distributed_frame(holdout=0, **options)
    with pytest.raises(ValueError, match="mae"):
        tune_distributed_frame(metric="balanced", holdout=1, **options)
    with pytest.raises(ValueError, match="No validation labels"):
        tune_distributed_frame(holdout=1, **options)
