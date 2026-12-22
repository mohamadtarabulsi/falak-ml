# SPDX-License-Identifier: SUL-1.0
"""Check grouped regressions on stores that open on different days."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt

_GROUPS = [
    forecast.LagGroup({1: [lt.Lag(1)]}),
    forecast.LagGroup({1: [lt.Lag(1)]}, groupby=["region"], time_agg="mean"),
    forecast.LagGroup(
        {1: [lt.RollingMean(4, min_samples=1)]}, partition_by=["promo"]
    ),
]
_DATES = pd.date_range("2025-01-01", periods=30, unit="ns")


def _stores(starts=(11, 0, 6, 0)):
    """The first store opens late, so its rows cannot set the calendar."""
    rng = np.random.default_rng(12)
    parts = [
        pd.DataFrame(
            {
                "unique_id": f"store{number}",
                "ds": _DATES[start:],
                "region": "north" if number < 2 else "south",
                "promo": rng.integers(0, 2, 30 - start),
                "y": rng.normal(size=30 - start) + 5 * number,
            }
        )
        for number, start in enumerate(starts)
    ]
    data = pd.concat(parts, ignore_index=True)
    return data.assign(known_at=pd.Timestamp("2024-12-01"))


def _inputs(data, origin, lead):
    """Looks up the three inputs of every row that has them all."""
    known = data[data["ds"] < origin].set_index(["unique_id", "ds"])
    rows = []
    for row in data.itertuples():
        newest = row.ds - pd.Timedelta(lead, unit="D")
        if (row.unique_id, newest) not in known.index:
            continue
        past = known.xs(newest, level="ds")
        shared = past.loc[past["region"] == row.region, "y"].mean()
        own = known.xs(row.unique_id)
        window = own.loc[newest - pd.Timedelta(3, unit="D") : newest]
        same = window.loc[window["promo"] == row.promo, "y"]
        if len(same):
            inputs = [past.loc[row.unique_id, "y"], shared, same.mean()]
            rows.append([row.unique_id, row.ds, row.y, *inputs])
    names = ["unique_id", "ds", "y", "own", "shared", "same"]
    return pd.DataFrame(rows, columns=names)


def _reference(data, origin, horizon):
    """Fits one model per lead on inputs found one row at a time."""
    parts = []
    for lead in range(1, horizon + 1):
        rows = _inputs(data, origin, lead)
        train = rows[rows["ds"] < origin]
        model = Ridge().fit(train.iloc[:, 3:].to_numpy(), train["y"])
        day = origin + pd.Timedelta(lead - 1, unit="D")
        test = rows[rows["ds"] == day]
        values = model.predict(test.iloc[:, 3:].to_numpy())
        parts.append(test[["unique_id", "ds"]].assign(prediction=values))
    table = pd.concat(parts).sort_values(["unique_id", "ds"])
    return table.reset_index(drop=True)


def _same(actual, expected):
    keys = ["unique_id", "ds", "prediction"]
    pd.testing.assert_frame_equal(
        actual[keys].reset_index(drop=True), expected, rtol=1e-9
    )


def test_stores_that_open_later_join_the_fit(tmp_path):
    data, origin = _stores(), _DATES[28]
    options = {"groups": _GROUPS, "horizon": 2, "estimator": Ridge()}
    history = data[data["ds"] < origin]
    fitted = forecast.fit_grouped_regression(
        history.sample(frac=1, random_state=5), **options
    )
    future = data[data["ds"] >= origin].drop(columns=["y", "region"])
    expected = _reference(data, origin, 2)
    assert len(expected) == 8
    _same(fitted.predict(future=future), expected)
    fitted.save(tmp_path / "stores.falak")
    loaded = type(fitted).load(tmp_path / "stores.falak")
    _same(loaded.predict(future=future), expected)
    early = forecast.fit_grouped_regression(
        history[history["ds"] < _DATES[27]], **options
    )
    early.update(history[history["ds"] == _DATES[27]])
    assert early.origin == origin
    pd.testing.assert_frame_equal(
        early.make_future_dataframe(), fitted.make_future_dataframe()
    )


def test_a_backtest_adds_a_store_once_it_has_a_past():
    # One promotion leaves a new store without a gap in its matches.
    data = _stores((24, 0, 6, 0)).assign(promo=1)
    folds = forecast.grouped_backtest(
        data, groups=_GROUPS, horizon=2, windows=4, estimator=Ridge()
    )
    sizes = folds.groupby("origin")["unique_id"].nunique()
    assert sizes.tolist() == [3, 3, 4, 4]
    for origin, fold in folds.groupby("origin"):
        started = data.groupby("unique_id")["ds"].transform("min") < origin
        _same(fold, _reference(data[started], origin, 2))
        joined = fold.merge(data, on=["unique_id", "ds"])
        assert joined["actual"].equals(joined["y"])


def test_every_store_must_reach_the_last_date():
    data = _stores()
    closed = data[(data["unique_id"] != "store2") | (data["ds"] < _DATES[20])]
    with pytest.raises(ValueError, match="No row for store2 on 2025-01-21"):
        forecast.fit_grouped_regression(closed, groups=_GROUPS)
