# SPDX-License-Identifier: SUL-1.0
"""Checks distributed training weights against hand-computed forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed import (
    fit_distributed,
    load_distributed,
)
from falak_ml.forecast.distributed_cv import distributed_backtest
from falak_ml.forecast.distributed_frame import fit_distributed_frame
from falak_ml.forecast.pooled import distributed_model


@pytest.fixture(name="client", scope="module")
def _client():
    """Starts two processes with uneven training samples."""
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


def _model(client, *, constant=True):
    lightgbm = pytest.importorskip("lightgbm.dask")
    return distributed_model(
        client,
        lags=[1],
        windows=[],
        ewm=[],
        calendar=False,
        estimator=lightgbm.DaskLGBMRegressor(
            verbosity=-1,
            n_estimators=1,
            learning_rate=1.0,
            num_leaves=2,
            min_child_samples=1000 if constant else 3,
        ),
    )


def _data():
    dates = pd.date_range("2025-01-01", periods=52)
    frame = pd.MultiIndex.from_product(
        [[1, 2, 11], dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    frame["promo"] = np.random.default_rng(31).integers(0, 2, len(frame))
    frame["known_at"] = dates[0] - pd.Timedelta(days=1)
    frame["available_at"] = frame["ds"]
    frame["y"] = 120.0 * frame["promo"] + frame["unique_id"]
    frame["volume"] = frame["unique_id"] * (1 + frame.index % 5)
    return frame


def _average(frame):
    return np.average(frame["y"], weights=frame["volume"])


def test_leaf_values_and_released_rows(client, tmp_path):
    # A single split on promo should produce the weighted mean in each leaf.
    dd = pytest.importorskip("dask.dataframe")
    frame = _data().drop(index=[0, 1, 52])
    frame.loc[15, "known_at"] = frame.loc[15, "ds"]
    frame.loc[20, "available_at"] = frame.loc[21, "ds"]
    frame.loc[120, "volume"] = 0
    eligible = frame.drop(index=[2, 53, 104, 15, 21, 120])
    shuffled = frame.sample(frac=1, random_state=2)
    config = _model(client, constant=False)
    options = {"sample_weight": "volume", "known": ["promo"]}
    model = fit_distributed_frame(
        dd.from_pandas(shuffled, npartitions=5, sort=False), config, **options
    )
    assert model.training_rows == (len(eligible),)
    future = model.make_future_dataframe().assign(
        promo=[0, 1, 0], known_at="2025-01-01"
    )
    expected = [
        _average(eligible[eligible["promo"] == flag])
        for flag in future["promo"]
    ]
    prediction = model.predict(future=future)
    np.testing.assert_allclose(prediction["prediction"], expected, atol=1e-5)
    path = tmp_path / "weighted.npz"
    model.save(path)
    local = load_distributed(path)
    pd.testing.assert_frame_equal(local.predict(future=future), prediction)
    other = fit_distributed(shuffled, config, **options)
    pd.testing.assert_frame_equal(other.predict(future=future), prediction)


def test_weighted_residuals_and_checkpoint(client, tmp_path):
    frame = _data()
    new = frame["ds"] >= pd.Timestamp("2025-02-16")
    history = frame[~new].copy()
    history.loc[history["unique_id"] == 2, "volume"] = 0
    config = _model(client)
    trained = fit_distributed(history, config, sample_weight="volume")
    expected = _average(history.drop(index=[0, 52, 104]))
    np.testing.assert_allclose(trained.predict()["prediction"], expected)
    path = tmp_path / "checkpoint.npz"
    trained.save(path)
    checkpoint = load_distributed(path)
    batch = frame[new].copy()
    batch.loc[46, "available_at"] = batch.loc[48, "ds"]
    current = checkpoint.refresh(
        batch.sample(frac=1, random_state=4), config, sample_weight="volume"
    )
    eligible = batch.drop(index=[47, 48])
    assert current.training_rows == (len(eligible),)
    np.testing.assert_allclose(
        current.predict()["prediction"], _average(eligible)
    )
    continued = checkpoint.resume(frame, config, sample_weight="volume")
    expected = _average(frame.drop(index=[0, 52, 104]))
    np.testing.assert_allclose(continued.predict()["prediction"], expected)
    single = batch.assign(volume=0)
    single.loc[51, "volume"] = 2
    one = checkpoint.refresh(single, config, sample_weight="volume")
    assert one.training_rows == (1,)
    np.testing.assert_allclose(one.predict()["prediction"], single.loc[51, "y"])


def test_weighted_folds_observe_release_and_refit_schedule(client):
    frame = _data()
    frame["available_at"] = frame["ds"] + pd.Timedelta(days=1)
    latest = frame["ds"].max()
    # Last fold's origin is the last target date. A weight released exactly
    # then and all later weights must be ignored, including malformed values.
    frame.loc[frame["available_at"] >= latest, "volume"] = -1
    forecasts = distributed_backtest(
        frame.sample(frac=1, random_state=31),
        {"weighted": _model(client)},
        horizon=1,
        windows=3,
        step=1,
        refit=2,
        max_history=12,
        sample_weight="volume",
    )
    means = []
    for index, (origin, rows) in enumerate(forecasts.groupby("origin")):
        if index % 2 == 0:
            history = frame[frame["available_at"] < origin]
            means.append(_average(history.groupby("unique_id").tail(11)))
        np.testing.assert_allclose(rows["prediction"], means[-1])
    assert len(set(means)) == 2


def test_invalid_weights_and_no_eligible_mass(client):
    frame = _data()
    config = _model(client)
    for name in ["y", "known_at", "promo", "missing"]:
        with pytest.raises(ValueError, match="weight column"):
            fit_distributed(frame, config, sample_weight=name, known=["promo"])
    for value in [-1, np.nan, np.inf, 1e-100, 1e100]:
        with pytest.raises(ValueError, match="sample_weight|volume"):
            fit_distributed(
                frame.assign(volume=value), config, sample_weight="volume"
            )
    frame["volume"] = (frame["ds"] == frame["ds"].min()).astype(int)
    with pytest.raises(ValueError, match="positive sample_weight"):
        fit_distributed(frame, config, sample_weight="volume")
