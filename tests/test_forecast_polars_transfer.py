# SPDX-License-Identifier: SUL-1.0
"""Test independent prediction states for selected and unseen series."""

import numpy as np
import pytest
from sklearn import base

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.polars_run import fit_polars

pl = pytest.importorskip("polars")


class _Sum(base.BaseEstimator):
    """Expose each supplied input through the prediction."""

    def fit(self, x, y):
        del x, y
        return self

    def predict(self, x):
        return x.sum(axis=1)


def _data(size=8):
    return pl.DataFrame(
        [
            {
                "unique_id": uid,
                "ds": 2 * i,
                "y": float(i + uid),
                "store": "east" if uid < 3 else "west",
                "past": i,
                "area": 2 * uid,
                "price": 5,
                "known_at": -1,
            }
            for uid in (1, 2, 3)
            for i in range(size)
        ]
    )


def _fit(data, **options):
    return fit_polars(
        data, {"sum": _Sum()}, horizon=[1, 3], freq=2, lags=[1], **options
    )


@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
def test_select_with_plan(strategy):
    """Select forecasts, retain sparse leads and isolate updates."""
    data = _data(11).with_columns(y=pl.when(pl.col("ds") < 16).then("y"))
    source = _fit(data, known=["price"], strategy=strategy)
    before = source.predict()
    selected = source.subset(pl.Series([3, 1]))
    expected = before.filter(pl.col("unique_id") != "2")
    assert selected.predict().equals(expected)
    assert selected.estimators is source.estimators
    new = _data(9).filter((pl.col("ds") == 16) & (pl.col("unique_id") != 2))
    selected.update(new)
    with pytest.raises(ValueError, match="future rows"):
        selected.predict()
    assert source.predict().equals(before)


def test_subset_checkpoint():
    """Allow a subset of an already updated unbounded history to resume."""
    source = _fit(_data(), expanding=True)
    source.update(_data(9).filter(pl.col("ds") == 16))
    selected = source.subset(np.array([1]))
    before = selected.predict()
    checkpoint = selected.checkpoint()
    new = _data(10).filter((pl.col("ds") == 18) & (pl.col("unique_id") == 1))
    selected.update(new)
    assert selected.resume(checkpoint).predict().equals(before)


def test_group_subset():
    """Preserve the original aggregate for every recursive step."""
    data = _data()
    options = dict(group_lag_transforms={1: [lt.Lag(1)]}, strategy="recursive")
    by_store = _fit(data, groupby=["store"], **options)
    pair = by_store.subset([1, 2])
    expected = by_store.predict().filter(pl.col("unique_id") != "3")
    assert pair.predict().equals(expected)
    for model in [by_store, _fit(data, **options)]:
        with pytest.raises(ValueError, match="complete groups"):
            model.subset(["1"])
    new = data.with_columns(unique_id=pl.col("unique_id") + 4)
    result = by_store.transfer(new).predict()
    assert result["prediction"].equals(by_store.predict()["prediction"])


@pytest.mark.parametrize(
    "ids",
    [[], [True], [None], ["missing"], [1, "1"], [1.0], np.array([[1]])],
)
def test_invalid_ids(ids):
    with pytest.raises(ValueError):
        _fit(_data()).subset(ids)


def test_scalar():
    with pytest.raises(TypeError, match="sequence"):
        _fit(_data()).subset("1")


def _new():
    return (
        _data()
        .filter(pl.col("unique_id") == 1)
        .drop("known_at", "price")
        .with_columns(unique_id=pl.lit("new"), area=pl.lit(10))
    )


def test_transfer():
    """New inputs use the new panel's own static, past and lag history."""
    source = _fit(_data(), known=["price"], past=["past"], static=["area"])
    original = source.checkpoint()
    target = source.transfer(_new().lazy())
    assert target.estimators is source.estimators
    plan = target.make_future_dataframe().with_columns(price=3, known_at=15)
    with pytest.raises(ValueError, match="future rows"):
        target.predict()
    with pytest.raises(ValueError, match="known_at"):
        target.predict(plan.with_columns(known_at=16))
    assert target.predict(plan)["prediction"].to_list() == [28, 28]
    target.update(_new().tail(1).with_columns(ds=16, y=101))
    plan = plan.with_columns(ds=pl.col("ds") + 2)
    assert target.predict(plan)["prediction"].to_list() == [121, 121]
    assert source.checkpoint().equals(original)


def test_fresh_ids():
    source = _fit(_data()).subset(["1"])
    with pytest.raises(ValueError, match="new series"):
        source.transfer(_data().filter(pl.col("unique_id") == 2))
    with pytest.raises(ValueError, match="new series"):
        source.transfer(_new()).transfer(_new())


def test_transfer_calendar():
    model = _fit(_data())
    new = _new()
    for early in [new.head(7), new.with_columns(ds=pl.col("ds") + 1)]:
        with pytest.raises(ValueError, match="calendar"):
            model.transfer(early)
    later = model.transfer(new.with_columns(ds=pl.col("ds") + 2))
    assert later.predict()["ds"].to_list() == [18, 22]


def test_incomplete():
    """Never consume hidden observations to initialize a new series."""
    model = _fit(_data())
    with pytest.raises(ValueError, match="complete"):
        model.transfer(_new().with_columns(y=pl.lit(None, dtype=pl.Float64)))
    with pytest.raises(ValueError, match="Unreleased"):
        model.transfer(_new().with_columns(available_at=16))
