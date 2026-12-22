# SPDX-License-Identifier: SUL-1.0
"""Verify raw and timestamp-level aggregation across groups of series."""

import operator

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from falak_ml.forecast import LagGroup
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.lag_group import grouped_lag_features
from falak_ml.forecast.lags import lag_features
from falak_ml.forecast.partitioned import partitioned_lag_features


def _data() -> pd.DataFrame:
    """Return two products in one store and one in another."""
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b", "c"], 8),
            "ds": list(pd.date_range("2022-01-01", periods=8)) * 3,
            "y": np.arange(24, dtype=float),
            "store": np.repeat(["east", "east", "west"], 8),
            "category": 1,
        }
    )


@pytest.mark.parametrize("time_agg", [None, "sum"])
@pytest.mark.parametrize("labels", [(), ("store",), ("store", "category")])
def test_mlforecast_parity(labels, time_agg):
    """Check ordinary published panels against MLForecast's pooled scans."""
    ml = pytest.importorskip("mlforecast")
    upstream = pytest.importorskip("mlforecast.lag_transforms")
    data = _data()
    data["y"] = np.random.default_rng(23).normal(size=len(data))
    scope = dict(groupby=list(labels)) if labels else dict(global_=True)

    def transforms(library, **options):
        return {
            1: [
                library.RollingMean(3, **options),
                library.RollingStd(2, **options),
                library.RollingQuantile(0.5, 3, **options),
                library.SeasonalRollingMean(2, 2, **options),
                library.ExpandingStd(**options),
            ],
            2: [library.ExpandingMean(**options)],
        }

    engine = ml.MLForecast(
        models=[Ridge()],
        freq="D",
        lag_transforms=transforms(upstream, time_agg=time_agg, **scope),
    )
    expected = engine.preprocess(data, dropna=False)
    actual = grouped_lag_features(
        data.sample(frac=1, random_state=10),
        groupby=labels,
        time_agg=time_agg,
        lag_transforms=transforms(lt),
        origin=data.ds.max(),
    )
    for name in actual.columns[2:]:
        np.testing.assert_allclose(actual[name], expected[name], atol=1e-9)


def test_grouped_windows():
    """Windows count timestamps, thresholds count observations."""
    data = _data().sample(frac=1, random_state=0)
    result = grouped_lag_features(
        data,
        groupby=["store", "category"],
        lag_transforms={
            1: [
                lt.RollingMean(3),
                lt.RollingStd(2),
                lt.ExpandingQuantile(0.25),
                lt.SeasonalExpandingSum(3),
                lt.Combine(
                    lt.RollingMean(2),
                    lt.Offset(lt.RollingMean(2), 1),
                    operator.sub,
                ),
            ]
        },
    )
    assert len(result) == 27
    assert (
        result.columns[2]
        == "groupby_store__category_rolling_mean_lag1_window_size3"
    )
    east = result.iloc[:9, 2:]
    np.testing.assert_allclose(east, result.iloc[9:18, 2:])
    assert east.iloc[0].isna().all()
    assert np.isnan(east.iloc[1, 0])
    assert east.iloc[2, 0] == 4.5
    assert east.iloc[1, 1] == pytest.approx(np.std([0, 8], ddof=1))
    assert east.iloc[1, 2] == 2
    assert east.iloc[4, 3] == 0 + 8 + 3 + 11
    assert east.iloc[4, 4] == 1
    assert np.isnan(result.iloc[20, 2])
    assert result.iloc[21, 2] == 17


@pytest.mark.parametrize(
    "agg, first",
    [("sum", 24), ("mean", 8), ("count", 3), ("max", 16), ("min", 0)],
)
def test_time_aggregation(agg, first):
    """Smooth one value for all members at each date."""
    result = grouped_lag_features(
        _data(),
        lag_transforms={1: [lt.Lag(1), lt.ExponentiallyWeightedMean(0.2)]},
        time_agg=agg,
    )
    assert result.columns[2] == f"global_lag1_time_agg{agg}"
    assert result.iloc[1, 2:].tolist() == [first, first]
    assert result.iloc[2, 3] == pytest.approx(
        first * 0.8 + result.iloc[2, 2] * 0.2
    )


@pytest.mark.parametrize("agg", [None, "mean", "count"])
def test_release_mask(agg):
    """Wait for every member at every timestamp or drop the expired label."""
    data = _data()
    data["available_at"] = data.ds
    data.loc[8, "available_at"] = data.ds.iloc[2]
    options = dict(
        lag_transforms={1: [lt.RollingSum(2, 1), lt.ExpandingMean()]},
        groupby=["store"],
        time_agg=agg,
    )
    result = grouped_lag_features(data, **options)
    assert result.iloc[1:3, 2:].isna().all().all()
    assert result.iloc[3, 2:].notna().all()
    assert result.iloc[19, 2:].notna().all()
    data.loc[8, "available_at"] = data.ds.iloc[5]
    delayed = grouped_lag_features(data, **options)
    data.loc[8, "y"] = 1e120
    changed = grouped_lag_features(data, **options)
    pd.testing.assert_series_equal(delayed.iloc[:, 2], changed.iloc[:, 2])
    assert changed.iloc[3:6, 2].notna().all()
    assert changed.iloc[3:6, 3].isna().all()
    assert changed.iloc[6, 3] > 0


@pytest.mark.parametrize("labels", ["store", ["store"] * 2, ["x"], ["ds"]])
def test_invalid_groups(labels):
    with pytest.raises(ValueError, match="groupby"):
        grouped_lag_features(
            _data(), groupby=labels, lag_transforms={1: [lt.ExpandingMean()]}
        )


def test_messages_name_the_column_and_the_series():
    request = {1: [lt.RollingMean(2)]}
    with pytest.raises(ValueError, match="has no column 'shop'"):
        grouped_lag_features(_data(), groupby=["shop"], lag_transforms=request)
    data = _data()
    data.loc[12, "store"] = "west"
    with pytest.raises(ValueError, match="b has several.*partition_by"):
        grouped_lag_features(data, groupby=["store"], lag_transforms=request)


@pytest.mark.parametrize("bad", [None, " ", "other", 0.1])
def test_group_labels(bad):
    data = _data()
    data["store"] = [bad, *data["store"].iloc[1:]]
    with pytest.raises(ValueError, match="labels"):
        grouped_lag_features(
            data, groupby=["store"], lag_transforms={1: [lt.ExpandingMean()]}
        )


def test_invalid_parameters():
    data = _data()
    for agg in (None, "unknown"):
        with pytest.raises(ValueError, match="time_agg"):
            grouped_lag_features(
                data, lag_transforms={1: [lt.Lag(1)]}, time_agg=agg
            )
    with pytest.raises(ValueError, match="lag_transforms"):
        grouped_lag_features(data, lag_transforms={})
    data["y"] = 1e308
    with pytest.raises(ValueError, match="Nonfinite"):
        grouped_lag_features(
            data, time_agg="sum", lag_transforms={1: [lt.ExpandingMean()]}
        )


def _reading(window, minimum, statistic):
    """Evaluates one statistic once enough single readings are known."""
    return statistic(window) if len(window) >= minimum else np.nan


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("first", [0, 3])
def test_thresholds_can_count_more_readings_than_dates(first, late):
    """Three products give up to three readings on each date."""
    data = _data().assign(offer=1, known_at="2021-12-01")
    data = data[(data["unique_id"] != "b") | (data["ds"].dt.day > first)]
    data["available_at"] = data["ds"] + pd.Timedelta(1, unit="h")
    if late:
        picked = data["y"] == 12
        data.loc[picked, "available_at"] += pd.Timedelta(2, unit="D")
    requests = {
        1: [
            lt.RollingMean(2, min_samples=5),
            lt.RollingMean(2, min_samples=6),
            lt.RollingMax(2, min_samples=7),
            lt.RollingStd(1),
            lt.SeasonalRollingQuantile(0.5, 2, 2, min_samples=5),
        ]
    }
    table = grouped_lag_features(data, lag_transforms=requests)
    same = partitioned_lag_features(
        data, partition_by=["offer"], groupby=(), lag_transforms=requests
    )
    for row in table.itertuples():
        age = (row.ds - data["ds"]).dt.days
        hidden = data["available_at"] >= row.ds
        expected = []
        for ages, minimum, statistic in (
            ([1, 2], 5, pd.Series.mean),
            ([1, 2], 6, pd.Series.mean),
            ([1, 2], 7, pd.Series.max),
            ([1], 2, pd.Series.std),
            ([1, 3], 5, pd.Series.median),
        ):
            window = age.isin(ages)
            value = _reading(data.loc[window, "y"], minimum, statistic)
            expected.append(np.nan if hidden[window].any() else value)
        np.testing.assert_allclose(row[3:], expected)
    np.testing.assert_allclose(
        same.iloc[:, 2:], table[table["ds"] < "2022-01-09"].iloc[:, 2:]
    )


def test_other_windows_hold_one_value_per_date():
    many = {1: [lt.RollingMean(2, min_samples=3)]}
    single = {1: [lt.RollingStd(1)]}
    data = _data().assign(offer=1, known_at="2021-12-01")
    for requests, text in ((many, "cannot exceed"), (single, "needs two")):
        with pytest.raises(ValueError, match=text):
            lag_features(data, lag_transforms=requests)
        with pytest.raises(ValueError, match=text):
            grouped_lag_features(data, lag_transforms=requests, time_agg="sum")
        with pytest.raises(ValueError, match=text):
            partitioned_lag_features(
                data, partition_by=["offer"], lag_transforms=requests
            )
        with pytest.raises(ValueError, match=text):
            LagGroup(requests, groupby=(), time_agg="mean")
        assert LagGroup(requests, groupby=()).time_agg is None
