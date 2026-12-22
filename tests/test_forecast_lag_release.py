# SPDX-License-Identifier: SUL-1.0
"""Check lag expression validation and availability at each decision time."""

import operator

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import lag_features
from falak_ml.forecast import lag_transforms as lt


def _daily():
    """A daily panel with release lags that cross the leap day."""
    dates = pd.date_range("2024-02-25", periods=24, unit="ns")
    delays = pd.to_timedelta([1, 0, 4, 0, 7, 0, 1, 0] * 3, unit="D")
    return pd.DataFrame(
        {
            "ds": dates,
            "y": np.arange(1.0, 25.0),
            "available_at": dates + delays,
        }
    )


@pytest.mark.parametrize("age", [1, 3, 5])
@pytest.mark.parametrize("period", [1, 3])
def test_actual_release_times(age, period):
    """Use an independent per-position check for each trailing window."""
    frame = _daily()
    std = lt.SeasonalRollingStd(period, 4, min_samples=1)
    total = lt.SeasonalRollingSum(period, 4, min_samples=1)
    mean = lt.SeasonalExpandingMean(period)
    combined = lt.Combine(total, lt.Offset(total, 2), operator.sub)
    result = lag_features(
        frame.sample(frac=1, random_state=37),
        lags=(),
        lag_transforms={age: [std, total, mean, combined]},
    )
    for pos, row in result.iterrows():
        indices = np.arange(pos - age, -1, -period)
        old = np.arange(pos - age - 2, -1, -period)
        expected = []
        for selected, operation in (
            (indices[:4], "std"),
            (indices[:4], "sum"),
            (indices, "mean"),
            (old[:4], "sum"),
        ):
            part = frame.iloc[selected]
            if len(part) <= int(operation == "std") or any(
                part.available_at >= row.ds
            ):
                expected.append(np.nan)
            else:
                expected.append(part.y.agg(operation))
        expected[-1] = expected[1] - expected[-1]
        np.testing.assert_allclose(row.iloc[2:].to_numpy(dtype=float), expected)


def test_nanosecond_cutoff_and_prefix():
    """Inputs released exactly at a forecast time become usable later."""
    frame = _daily().iloc[:8].copy()
    frame["available_at"] = frame.ds
    now = frame.ds.iloc[3]
    frame.loc[1, "available_at"] = now
    request = {
        1: [
            lt.RollingMean(2, 1),
            lt.ExponentiallyWeightedMean(0.5),
            lt.Offset(lt.ExponentiallyWeightedMean(0.5), 1),
            lt.ExpandingSum(),
        ]
    }
    blocked = lag_features(frame, lags=(), lag_transforms=request)
    assert blocked.iloc[3, 2:].isna().all()
    assert blocked.iloc[4, 2:].tolist() == [3.5, 3.125, 2.25, 10]
    frame.loc[1, "available_at"] = now - pd.Timedelta(1, "ns")
    visible = lag_features(frame, lags=(), lag_transforms=request, origin=now)
    assert visible.iloc[-1, 1] == now
    assert visible.iloc[-1, 2:].tolist() == [2.5, 2.25, 1.5, 6]


def test_expired_late_label_cannot_change_roundoff():
    """Tiny results must not expose expired observations in the accumulator."""
    frame = _daily()
    frame["available_at"] = frame.ds
    frame.loc[0, "available_at"] = frame.ds.iloc[12]
    transforms = [lt.RollingSum(3), lt.RollingStd(3), lt.RollingMean(3)]
    request = {1: transforms, 4: transforms}
    clean = lag_features(frame, lags=(), lag_transforms=request)
    frame.loc[0, "y"] = 1e140
    changed = lag_features(frame, lags=(), lag_transforms=request)
    pd.testing.assert_frame_equal(changed, clean, check_exact=True)
    truncated = lag_features(
        frame, lags=(), lag_transforms=request, origin=frame.ds.iloc[11]
    )
    pd.testing.assert_frame_equal(truncated, clean.iloc[:12], check_exact=True)


def test_division_by_zero_and_overflow():
    """Zero denominators give missing ratios and overflow raises."""
    data = _daily().drop(columns="available_at")
    data.loc[0, "y"] = 0
    ratio = lt.Combine(lt.Lag(1), lt.Lag(2), operator.truediv)
    result = lag_features(data, lags=(), lag_transforms={1: [ratio]})
    assert np.isnan(result.iloc[2, -1])
    assert result.iloc[3, -1] == 1.5
    data.loc[1, "y"] = 1e300
    square = lt.Combine(lt.Lag(1), lt.Lag(1), operator.mul)
    with pytest.raises(ValueError, match="Nonfinite"):
        lag_features(data, lags=(), lag_transforms={1: [square]})


def test_short_prefix_and_very_long_season():
    """Avoid allocating an empty or unbounded seasonal history."""
    request = {
        1: [
            lt.SeasonalRollingMean(10**18, 4, 1),
            lt.SeasonalExpandingStd(10**18),
            lt.RollingMean(10**18),
            lt.Offset(lt.ExpandingSum(), 10**18),
        ]
    }
    frame = _daily().drop(columns="available_at")
    result = lag_features(frame, lags=(), lag_transforms=request)
    assert result.iloc[:, -3:].isna().all().all()
    np.testing.assert_allclose(result.iloc[1:, 2], frame.y)
    first = lag_features(
        frame, lags=(), lag_transforms=request, origin=frame.ds.iloc[0]
    )
    assert first.iloc[0, 2:].isna().all()


@pytest.mark.parametrize(
    "requests",
    [
        {},
        [lt.ExpandingMean()],
        {True: [lt.ExpandingMean()]},
        {1: []},
        {1: ["rolling_mean"]},
        {1: [lt.ExpandingMean]},
        {1: [lt.ExpandingMean(), lt.ExpandingMean()]},
        {1: [lt.RollingStd(1)]},
        {1: [lt.RollingMean(0)]},
        {1: [lt.RollingMin(4, 5)]},
        {1: [lt.RollingMax(2, False)]},
        {1: [lt.SeasonalExpandingSum(0)]},
        {1: [lt.SeasonalRollingQuantile(1.0, 3, 2)]},
        {1: [lt.RollingQuantile(np.nan, 3)]},
        {1: [lt.ExponentiallyWeightedMean(True)]},
        {1: [lt.ExponentiallyWeightedMean(np.inf)]},
        {1: [lt.Offset(lt.ExpandingMean(), -1)]},
        {1: [lt.Offset(lt.ExpandingMean(), 1.5)]},
        {1: [lt.Offset(lt.Lag(3), -3)]},
        {1: [lt.Combine(lt.Lag(1), lt.Lag(2), np.roll)]},
        {1: [lt.Lag(1)]},
    ],
)
def test_invalid_requests(requests):
    """Reject malformed input, duplicate names and unsafe operators."""
    with pytest.raises(ValueError):
        lag_features(_daily(), lag_transforms=requests)


def test_invalid_data_and_calendar():
    """Use the same regular calendar and finite-label checks as plain lags."""
    frame = _daily()
    options = {1: [lt.ExpandingQuantile(0.7)]}
    with pytest.raises(ValueError):
        lag_features(frame.drop(index=5), lag_transforms=options)
    with pytest.raises(ValueError):
        lag_features(frame, lag_transforms=options, origin="2024-02-25 12:00")
    with pytest.raises(ValueError):
        lag_features(frame.assign(y=np.inf), lag_transforms=options)
