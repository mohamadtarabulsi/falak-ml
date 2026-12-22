# SPDX-License-Identifier: SUL-1.0
"""Compare composable lag features against independent calculations."""

import operator

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import lag_features
from falak_ml.forecast import lags
from falak_ml.forecast import lag_transforms as lt


def _sample(size=40):
    """Two panels with different orders of magnitude and interleaved rows."""
    return pd.DataFrame(
        {
            "unique_id": ["b", "a"] * size,
            "ds": pd.date_range("2024-02-17", periods=size).repeat(2),
            "y": np.random.default_rng(55).normal(size=2 * size)
            + np.tile([0, 50], size),
        }
    )


def _common(module):
    """Ordinary requests supported by both libraries."""
    window = module.RollingMean(7)
    return {
        1: [
            window,
            module.RollingStd(3, 2),
            module.RollingMin(5),
            module.RollingMax(5),
            module.RollingQuantile(0.8, 5),
            module.SeasonalRollingMean(3, 2, 1),
            module.SeasonalRollingMin(3, 4),
            module.SeasonalRollingMax(3, 4),
            module.SeasonalRollingStd(3, 4),
            module.SeasonalRollingQuantile(0.2, 3, 4),
            module.ExpandingMean(),
            module.ExpandingMin(),
            module.ExpandingMax(),
            module.ExpandingStd(),
            module.ExpandingQuantile(0.4),
            module.ExponentiallyWeightedMean(0.25),
            module.Combine(window, module.Offset(window, 7), operator.sub),
            module.Combine(module.Lag(2), window, operator.add),
        ],
        3: [
            module.Offset(module.ExpandingMean(), -1),
            module.RollingQuantile(0.2, 5, 2),
        ],
    }


def test_matches_mlforecast():
    """Check names and values for the shared local transform API."""
    upstream = pytest.importorskip("mlforecast.lag_transforms")
    engineering = pytest.importorskip("mlforecast.feature_engineering")
    data = _sample().sort_values(["unique_id", "ds"]).reset_index(drop=True)
    reference = engineering.transform_exog(
        data, lag_transforms=_common(upstream)
    )
    result = lag_features(
        data, origin=data.ds.max(), lags=(), lag_transforms=_common(lt)
    )
    assert list(result) == [
        key.removeprefix("y_") for key in reference if key != "y"
    ]
    for column in result.columns[2:]:
        np.testing.assert_allclose(
            result[column],
            reference[f"y_{column}"],
            rtol=1e-9,
            atol=1e-10,
            err_msg=column,
        )


@pytest.mark.parametrize("threads", [1, 3])
def test_offset_and_combine(threads):
    """Share a rolling mean across offsets and reuse a plain point lag."""
    data = _sample()
    mean = lt.RollingMean(5, min_samples=2)
    delta = lt.Combine(mean, lt.Offset(mean, 3), operator.sub)
    result = lag_features(
        data.iloc[::-1],
        lags=(2,),
        rolling=(4,),
        lag_transforms={
            1: [mean, delta, lt.Combine(lt.Lag(2), delta, operator.mul)],
            4: [mean],
        },
        num_threads=threads,
    )
    assert list(result)[:5] == [
        "unique_id",
        "ds",
        "lag2",
        "rolling_mean_4",
        "rolling_std_4",
    ]
    for key, group in result.groupby("unique_id"):
        values = data.loc[data.unique_id == key, "y"].reset_index(drop=True)
        values = values.reindex(range(len(group)))
        recent = values.shift().rolling(5, min_periods=2).mean()
        previous = recent.shift(3)
        expected = np.column_stack(
            [
                recent,
                recent - previous,
                values.shift(2) * (recent - previous),
                previous,
            ]
        )
        np.testing.assert_allclose(group.iloc[:, -4:], expected, atol=1e-12)


def test_seasonal_expanding():
    """Compare all seasonal expanding statistics with pandas."""
    result = lag_features(
        _sample(),
        lags=(),
        lag_transforms={
            2: [
                lt.SeasonalExpandingMean(3),
                lt.SeasonalExpandingSum(3),
                lt.SeasonalExpandingMin(3),
                lt.SeasonalExpandingMax(3),
                lt.SeasonalExpandingStd(3),
                lt.SeasonalExpandingQuantile(0.7, 3),
            ]
        },
    )
    for key, group in result.groupby("unique_id"):
        data = _sample()
        values = data.loc[data.unique_id == key, "y"].reset_index(drop=True)
        for phase in range(3):
            prefix = (
                values.reindex(range(len(group))).shift(2)[phase::3].expanding()
            )
            expected = np.column_stack(
                [
                    prefix.mean(),
                    prefix.sum(),
                    prefix.min(),
                    prefix.max(),
                    prefix.std(),
                    prefix.quantile(0.7),
                ]
            )
            np.testing.assert_allclose(group.iloc[phase::3, 2:], expected)


def test_nested_differences_keep_distinct_names():
    """Different bracketings must not share a cached result."""
    a = lt.Lag(1)
    b = lt.Lag(2)
    c = lt.Lag(3)
    left = lt.Combine(lt.Combine(a, b, operator.sub), c, operator.sub)
    right = lt.Combine(a, lt.Combine(b, c, operator.sub), operator.sub)
    result = lag_features(
        _sample(4).assign(y=2.0),
        lags=(),
        lag_transforms={1: [left, right]},
    )
    assert result.columns.is_unique
    assert result.iloc[-1, -2:].tolist() == [-2, 2]


def test_window_scanned_once(monkeypatch):
    """Different ages of a common on-time window need just one scan."""

    original = getattr(lags, "_source")
    calls = []

    def counted(*args):
        calls.append(args[-1])
        return original(*args)

    monkeypatch.setattr(lags, "_source", counted)
    week = lt.RollingMean(7)
    lag_features(
        _sample(),
        lags=(),
        lag_transforms={age: [week] for age in (14, 7, 3, 1)},
    )
    assert calls == [1]
