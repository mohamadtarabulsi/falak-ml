# SPDX-License-Identifier: SUL-1.0
"""Check rolling windows against independent references across panel rows."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _lag_scans
from falak_ml.forecast import grouped_lag_features
from falak_ml.forecast import lag_features
from falak_ml.forecast import lag_transforms as lt


@pytest.mark.parametrize("width", [2, 3, 7, 10, 28, 51, 52, 99, None])
def test_window_scans(width):
    """Verify even, odd, partial and expanding windows on independent rows."""
    values = np.random.default_rng(17).normal(size=(16, 52))
    for stat in ("min", "max", "mean", "sum", "std", "q0.25"):
        expected = np.empty_like(values)
        for i in range(values.shape[1]):
            start = 0 if width is None else max(0, i + 1 - width)
            window = values[:, start : i + 1]
            if stat == "std":
                expected[:, i] = np.std(window, axis=1, ddof=1) if i else np.nan
            elif stat == "q0.25":
                expected[:, i] = np.quantile(window, 0.25, axis=1)
            else:
                expected[:, i] = getattr(np, stat)(window, axis=1)
        observed = _lag_scans.scan(values, width, stat)
        np.testing.assert_allclose(observed, expected, atol=1e-13)


def _spike():
    return pd.DataFrame(
        {"ds": pd.date_range("2024", periods=7), "y": [1e16, 1, 2, 3, 4, 5, 6]}
    )


def test_outlier_leaves_window():
    """A distant spike must leave no rounding artifacts in later windows."""
    frame = _spike()
    direct = lag_features(frame, lags=(), rolling=[3], statistics=["std"])
    transforms = {1: [lt.RollingStd(3), lt.SeasonalRollingStd(2, 3)]}
    out = lag_features(frame, lags=(), lag_transforms=transforms)
    np.testing.assert_allclose(direct.iloc[4:, 2], 1.0)
    np.testing.assert_allclose(out.iloc[4:, 2], 1.0)
    np.testing.assert_allclose(out.iloc[-2:, 3], 2.0)


@pytest.mark.parametrize("aggregate", [None, "sum"])
def test_grouped_spike(aggregate):
    """Pool all raw observations or first combine them at each timestamp."""
    frame = pd.concat([_spike().assign(unique_id=i) for i in range(2)])
    features = grouped_lag_features(
        frame, lag_transforms={1: [lt.RollingStd(3)]}, time_agg=aggregate
    )
    target = np.std([1, 1, 2, 2, 3, 3], ddof=1) if aggregate is None else 2.0
    np.testing.assert_allclose(
        features.iloc[:, 2].to_numpy().reshape(2, 8)[:, 4:], target
    )


def test_centered_rolling_variance():
    """Measure variation about a large common level across block boundaries."""
    base = np.random.default_rng(51).integers(-15, 15, (3, 51)).astype(float)
    observed = _lag_scans.scan(base + 1e15, 9, "std")
    expected = np.std(
        np.lib.stride_tricks.sliding_window_view(base, 9, axis=1),
        axis=2,
        ddof=1,
    )
    np.testing.assert_allclose(observed[:, 8:], expected, atol=1e-13)


def test_future_suffix():
    """Extra calendar slots cannot turn into observations in new lags."""
    frame = _spike().assign(y=np.arange(7, dtype=float))
    with_future = frame.copy()
    with_future.loc[5:, "y"] = np.nan
    pd.testing.assert_frame_equal(
        lag_features(with_future), lag_features(frame.iloc[:5])
    )
