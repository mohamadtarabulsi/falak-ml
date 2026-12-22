# SPDX-License-Identifier: SUL-1.0
"""Check pooled raw measurements against explicit observation windows."""

import operator

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt

pl = pytest.importorskip("polars")


def _data(start=0, end=18):
    return pl.DataFrame(
        [
            {
                "unique_id": store,
                "region": store // 2,
                "ds": day,
                "y": float(10 * store + (day * (store + 1)) % 17),
            }
            for store in range(4)
            for day in range(start, end)
        ]
    )


def _features(y, day):
    members = y.reshape(2, 2, -1)[:, :, max(0, day - 2) : day]
    spread = np.std(members, axis=(1, 2), ddof=1)
    quartile = np.quantile(members, 0.75, axis=(1, 2))
    return np.column_stack([spread, quartile]).repeat(2, axis=0)


def _reference(strategy, end):
    y = _data()["y"].to_numpy().reshape(4, -1)
    x = np.stack([_features(y, i) for i in range(1, 19)], axis=1)
    observed = _data(end=end)["y"].to_numpy().reshape(4, -1)
    predictions = []
    for lead in range(1, 4):
        step = 1 if strategy == "recursive" else lead
        model = Ridge().fit(x[:, :-step].reshape(-1, 2), y[:, step:].ravel())
        values = model.predict(_features(observed, observed.shape[1]))
        predictions.append(values)
        if strategy == "recursive":
            observed = np.column_stack((observed, values))
    return np.array(predictions).T.ravel()


@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_raw_windows_fit_replay_update(tmp_path, strategy):
    """Include every store even when several rows share a timestamp."""
    regional = forecast.LagGroup(
        {1: [lt.RollingStd(2), lt.RollingQuantile(0.75, 2)]},
        groupby=["region"],
        time_agg=None,
    )
    model = forecast.fit_polars(
        _data().lazy(),
        {"ridge": Ridge()},
        freq=1,
        lags=(),
        horizon=3,
        strategy=strategy,
        group_lag_transforms=[regional],
    )
    np.testing.assert_allclose(
        model.predict()["prediction"], _reference(strategy, 18)
    )
    path = tmp_path / "panel.falak"
    model.save(path)
    restored = forecast.PolarsFitted.load(path)
    restored.update(_data(18, 21))
    np.testing.assert_allclose(
        restored.predict()["prediction"], _reference(strategy, 21)
    )


def test_raw_windows_staggered_starts():
    """Measure width in dates and count all observations actually present."""
    data = _data().filter((pl.col("unique_id") != 1) | (pl.col("ds") >= 4))
    rolling = lt.RollingMean(3)
    transforms = [
        lt.ExpandingMean(),
        lt.SeasonalRollingSum(2, 2),
        lt.Combine(rolling, lt.Offset(rolling, 1), operator.sub),
    ]
    prepared = forecast.preprocess_polars(
        data,
        freq=1,
        lags=(),
        time_agg=None,
        groupby=["region"],
        group_lag_transforms={1: transforms},
        horizon=1,
    )
    rows = prepared.to_frame()
    assert rows.height == 2 * (18 - 4) + 2 * (18 - 3)
    for row in rows.iter_rows(named=True):
        day = row["origin"]
        region = int(row["unique_id"]) // 2
        values = data.filter(
            (pl.col("region") == region) & (pl.col("ds") < day)
        )
        dates, y = values["ds"].to_numpy(), values["y"].to_numpy()
        previous = y[(dates >= day - 4) & (dates < day - 1)]
        expected = [
            y.mean(),
            y[np.isin(dates, [day - 1, day - 3])].sum(),
            y[dates >= day - 3].mean() - previous.mean(),
        ]
        np.testing.assert_allclose(
            [row[name] for name in prepared.feature_names], expected
        )


def test_delayed_observation_blocks_global_window():
    """Suppress every affected issue date until all members are public."""
    delayed = (pl.col("unique_id") == 1) & (pl.col("ds") == 6)
    data = _data().with_columns(
        available_at=pl.when(delayed).then(8).otherwise(pl.col("ds"))
    )
    options = dict(
        freq=1,
        lags=(),
        time_agg=None,
        group_lag_transforms={1: [lt.RollingMean(2)]},
        horizon=1,
    )
    original = forecast.preprocess_polars(data, **options)
    rows = original.to_frame()
    assert set(rows["origin"]) == set(range(1, 18)) - {7, 8}
    perturbed = data.with_columns(
        y=pl.when(delayed).then(1e30).otherwise(pl.col("y"))
    )
    other = forecast.preprocess_polars(perturbed, **options)
    assert rows.select(original.feature_names).equals(
        other.to_frame().select(original.feature_names)
    )
    assert (
        forecast.polars_cv(
            data, {"ridge": Ridge()}, windows=2, **options
        ).height
        == 8
    )


def test_no_implied_order_within_dates():
    """A point or stateful smoother needs an explicit reduction."""
    with pytest.raises(ValueError, match="time_agg"):
        forecast.preprocess_polars(
            _data(),
            freq=1,
            lags=(),
            horizon=1,
            time_agg=None,
            group_lag_transforms={1: [lt.ExponentiallyWeightedMean(0.5)]},
        )


def test_thresholds_match_the_pandas_table():
    """A regional pair needs three readings, more than its two dates."""
    requests = {1: [lt.RollingMean(2, min_samples=3), lt.RollingStd(1)]}
    regional = forecast.LagGroup(requests, groupby=["region"])
    data = _data().filter(pl.col("unique_id") + pl.col("ds") > 1)
    table = forecast.preprocess_polars(
        data,
        freq=1,
        horizon=1,
        strategy="recursive",
        lags=(1,),
        group_lag_transforms=[regional],
    ).to_frame()
    expected = forecast.lag_features(
        data.to_pandas(), lags=(1,), groups=[regional], freq=1
    )
    expected = expected[expected["ds"] < 18].dropna()
    names = expected.columns[2:].tolist()
    assert len(table) == len(expected) > 60
    np.testing.assert_allclose(
        table.sort("unique_id", "ds").select(names).to_numpy(),
        expected[names],
    )
