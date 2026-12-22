# SPDX-License-Identifier: SUL-1.0
"""Checks how distributed training examples are balanced across workers."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _distributed_mix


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


def _model(client):
    lightgbm = pytest.importorskip("lightgbm.dask")
    return forecast.distributed_model(
        client,
        estimator=lightgbm.DaskLGBMRegressor(
            n_estimators=1,
            num_leaves=2,
            learning_rate=1.0,
            min_child_samples=5,
            random_state=0,
            verbosity=-1,
        ),
        lags=[1],
        windows=[],
        ewm=[],
        calendar=False,
        mix_rows=True,
    )


def _panel():
    data = []
    for name, count, level in [("a", 101, 10.0), ("b", 201, 1000.0)]:
        dates = pd.date_range(end="2025-01-01", periods=count)
        data.append(pd.DataFrame({"unique_id": name, "ds": dates, "y": level}))
    return pd.concat(data, ignore_index=True)


def test_mixing_is_opt_in():
    assert not forecast.distributed_model(None).mix_rows
    with pytest.raises(ValueError, match="mix_rows"):
        forecast.distributed_model(None, mix_rows=1)


def _distribute(client, tables, workers):
    arrays = pytest.importorskip("dask.array")
    blocks = [
        client.submit(
            SimpleNamespace, rows=table, workers=[workers[i % 2]], pure=False
        )
        for i, table in enumerate(tables)
    ]
    with client.as_current():
        parts = _distributed_mix.parts(
            client, arrays, blocks, [t.shape for t in tables], True
        )
        return client.gather(client.compute(parts))


def test_balanced_repeatable_complete_rows(client):
    # Simulate weight, lag and target. Compare every row after a change
    # of worker placement, including a small block and an empty one.
    keys = np.arange(69, dtype=float)
    source = np.column_stack([keys + 1, keys, -keys])
    tables = np.split(source, [0, 1, 18])
    workers = sorted(client.nthreads())
    first = _distribute(client, tables, workers)
    second = _distribute(client, tables, workers[::-1])
    assert [len(t) for t in first] == [35, 34]
    for original, repeat in zip(first, second, strict=True):
        np.testing.assert_array_equal(original, repeat)
        # Both phases of a repeating two-day signal appear on each worker.
        ids = original[:, 1]
        for start, stop in [(1, 18), (18, 69)]:
            section = ids[(ids >= start) & (ids < stop)]
            assert set(section % 2) == {0, 1}
    joined = np.vstack(first)
    np.testing.assert_array_equal(joined[joined[:, 1].argsort()], source)


def test_weighted_means_use_only_eligible_training_examples(client):
    dd = pytest.importorskip("dask.dataframe")
    frame = _panel()
    frame["promo"] = (frame["unique_id"] == "b").astype(int)
    frame["available_at"] = frame["ds"]
    frame["known_at"] = frame["ds"] - pd.Timedelta(days=1)
    frame["volume"] = 1 + frame.index % 5
    frame["y"] += frame.index % 7
    frame.loc[7, "known_at"] = frame.loc[7, "ds"]
    frame.loc[10, "available_at"] = frame.loc[11, "ds"]
    frame.loc[20, "volume"] = 0
    eligible = frame.drop(index=[0, 101, 7, 11, 20])
    expected = [
        np.average(group["y"], weights=group["volume"])
        for _, group in eligible.groupby("unique_id")
    ]
    config = _model(client)
    options = {"sample_weight": "volume", "known": ["promo"]}
    shuffled = frame.sample(frac=1, random_state=3)
    table = dd.from_pandas(shuffled, npartitions=4, sort=False)
    for fitted in (
        forecast.fit_distributed(frame, config, **options),
        forecast.fit_distributed_frame(table, config, **options),
    ):
        assert fitted.training_rows == (len(eligible),)
        future = fitted.make_future_dataframe().assign(
            promo=[0, 1], known_at="2025-01-01"
        )
        values = fitted.to_local().predict(future=future)["prediction"]
        np.testing.assert_allclose(values, expected, atol=1e-4)


def test_backtest_mixes_after_release_filtering(client):
    panel = _panel().groupby("unique_id").tail(100).copy()
    panel["available_at"] = panel["ds"]
    hidden = panel["ds"] == pd.Timestamp("2024-12-31")
    panel.loc[hidden, "available_at"] = pd.Timestamp("2025-01-01")
    panel.loc[hidden, "y"] = 1000000.0
    results = forecast.backtest(
        panel,
        models={"mixed": _model(client)},
        horizon=1,
        windows=1,
        level=None,
    )
    values = results.sort_values("unique_id")["prediction"]
    np.testing.assert_allclose(values, [10.0, 1000.0], atol=1e-4)
