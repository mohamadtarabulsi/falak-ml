# SPDX-License-Identifier: SUL-1.0
"""Checks ETT benchmark layouts, rolling dates and sensor availability."""

import dataclasses
import hashlib

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import (
    ETTBenchmark,
    datasets,
    ett_benchmark,
    regression,
    seasonal,
)


def _cache(monkeypatch, tmp_path, name):
    """Pins a local source with unique position and channel signatures."""
    item = datasets.CATALOG[name]
    dates = pd.date_range(item.start, periods=item.periods, freq=item.freq)
    source = pd.DataFrame({"date": dates})
    for index, target in enumerate(item.targets):
        source[target] = np.arange(len(dates)) % 47 + 100 * index
    payload = source.to_csv(index=False).encode()
    digest = hashlib.sha256(payload).hexdigest()
    (tmp_path / f"{digest}.csv").write_bytes(payload)
    monkeypatch.setitem(
        datasets.CATALOG,
        name,
        dataclasses.replace(item, sha256=digest, size=len(payload)),
    )


@pytest.fixture(name="benchmark")
def _benchmark(monkeypatch, tmp_path):
    _cache(monkeypatch, tmp_path, "etth1")
    return ett_benchmark("etth1", cache_dir=tmp_path, offline=True)


@pytest.mark.parametrize("name, factor", [("etth2", 1), ("ettm2", 4)])
def test_canonical_splits(name, factor, monkeypatch, tmp_path):
    """Preserves original units and excludes unused rows from evaluation."""
    _cache(monkeypatch, tmp_path, name)
    item = datasets.CATALOG[name]
    benchmark = ett_benchmark(name, task="M", cache_dir=tmp_path, offline=True)
    assert isinstance(benchmark, ETTBenchmark)
    assert benchmark.freq == item.freq
    assert not benchmark.past
    start = pd.Timestamp("2016-07-01")
    for split, days in (
        (benchmark.train, 360),
        (benchmark.validation, 120),
        (benchmark.test, 120),
    ):
        count = days * 24 * factor
        assert len(split) == 7 * count
        assert set(split.unique_id) == set(item.targets)
        assert split.ds.min() == start
        expected = pd.date_range(start, periods=count, freq=item.freq)
        assert expected.equals(pd.DatetimeIndex(split.ds.unique()))
        start += pd.Timedelta(days, "D")
    oil = ett_benchmark(name, task="S", cache_dir=tmp_path, offline=True)
    assert not oil.past
    pd.testing.assert_frame_equal(
        oil.test,
        benchmark.test.query("unique_id == 'OT'").reset_index(drop=True),
    )
    assert oil.test.y.iat[0] == 600 + (480 * 24 * factor) % 47
    assert oil.test.ds.max() < pd.Timestamp(item.start) + pd.Timedelta(600, "D")


def test_load_channels_are_observed_only(benchmark):
    """Changing loads after the issuance cannot change the first forecast."""
    assert benchmark.past == ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL")
    assert benchmark.train.iloc[0].tolist() == [
        "OT",
        pd.Timestamp("2016-07-01"),
        600,
        0,
        100,
        200,
        300,
        400,
        500,
    ]
    models = {"ridge": regression(lags=(1, 24), windows=(), strategy="stacked")}
    options = dict(horizon=24, step=2880, max_history=720)
    initial = benchmark.backtest(models, **options)
    benchmark.validation.loc[:, list(benchmark.past)] = 50000.0
    altered = benchmark.backtest(models, **options)
    pd.testing.assert_frame_equal(initial, altered)
    assert len(initial) == 24
    assert initial.ds.min() == benchmark.validation.ds.min()
    assert initial.train_end.eq(benchmark.train.ds.max()).all()
    assert initial.n_train.eq(720).all()


def test_uneven_steps_are_anchored_to_start_of_test(benchmark):
    """Includes validation in history and trims the partial final window."""
    result = benchmark.backtest(
        {"last": seasonal(1)}, horizon=8, step=1000, split="test"
    )
    assert len(result) == 24
    assert result.ds.min() == benchmark.test.ds.min()
    assert result.ds.max() == benchmark.test.ds.iat[2007]
    assert result.train_end.min() == benchmark.validation.ds.max()
    assert result.n_train.unique().tolist() == [11520, 12520, 13520]
    assert result.prediction.iloc[:8].eq(benchmark.validation.y.iat[-1]).all()
    np.testing.assert_array_equal(result.actual[:8], benchmark.test.y[:8])


def test_invalid_settings(benchmark):
    with pytest.raises(ValueError, match="etth1"):
        ett_benchmark("air_passengers")
    with pytest.raises(ValueError, match="task"):
        ett_benchmark("etth1", task="unknown")
    with pytest.raises(ValueError, match="split"):
        benchmark.backtest({}, split="train", horizon=4)
    with pytest.raises(ValueError, match="horizon"):
        benchmark.backtest({}, horizon=2881)
    with pytest.raises(ValueError, match="step"):
        benchmark.backtest({}, horizon=1, step=0)
