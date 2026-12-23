# SPDX-License-Identifier: SUL-1.0
"""Compare panel lag features with independent, timestamp-aware references."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import lags


def _panel(length=50):
    """Make unequal series with a nontrivial input order."""
    return pd.DataFrame(
        {
            "unique_id": ["b", "a"] * length,
            "ds": pd.date_range("2024-01-01", periods=length, unit="ns").repeat(
                2
            ),
            "y": np.random.default_rng(93).normal(size=2 * length),
        }
    )


@pytest.mark.parametrize("threads", [1, 2])
def test_matches_pandas_for_every_series_and_timestamp(threads):
    """Compare all features including the additional prediction row."""
    frame = _panel()
    original = frame.copy()
    actual = lags.lag_features(
        frame, rolling=[2, 10], ewm=0.3, expanding=True, num_threads=threads
    )
    expected = []
    for name, group in frame.groupby("unique_id"):
        dates = pd.date_range(group.ds.min(), periods=len(group) + 1)
        values = group.set_index("ds").y.reindex(dates)
        past = values.shift()
        result = pd.DataFrame({"unique_id": name, "ds": dates}, index=dates)
        for offset in (1, 7, 14):
            result[f"lag{offset}"] = values.shift(offset)
        for window in (2, 10):
            result[f"rolling_mean_{window}"] = past.rolling(window).mean()
            result[f"rolling_std_{window}"] = past.rolling(window).std()
        result["expanding_mean"] = past.expanding().mean()
        result["ewm_mean"] = past.ewm(alpha=0.3, adjust=False).mean()
        expected.append(result)
    pd.testing.assert_frame_equal(
        actual, pd.concat(expected, ignore_index=True), rtol=1e-10, atol=1e-11
    )
    pd.testing.assert_frame_equal(original, frame)


def test_releases_are_checked_at_each_row_and_per_series():
    """An explicit slow loop must agree even with out-of-order releases."""
    frame = _panel()
    delays = np.random.default_rng(46).choice([0, 0, 0, 1, 2, 6], len(frame))
    frame["available_at"] = frame.ds + pd.to_timedelta(delays, unit="D")
    actual = lags.lag_features(
        frame, lags=[1, 3, 52], rolling=[3, 8, 52], expanding=True, ewm=0.6
    )
    for row in actual.itertuples():
        history = frame[
            (frame.unique_id == row.unique_id) & (frame.ds < row.ds)
        ]
        visible = history.y.where(history.available_at < row.ds)
        for offset in (1, 3, 52):
            value = visible.iloc[-offset] if len(visible) >= offset else np.nan
            np.testing.assert_allclose(getattr(row, f"lag{offset}"), value)
        for window in (3, 8, 52):
            tail = visible.tail(window)
            mean = tail.mean() if tail.count() == window else np.nan
            std = tail.std() if tail.count() == window else np.nan
            np.testing.assert_allclose(
                getattr(row, f"rolling_mean_{window}"), mean
            )
            np.testing.assert_allclose(
                getattr(row, f"rolling_std_{window}"), std
            )
        np.testing.assert_allclose(
            row.expanding_mean, visible.mean(skipna=False)
        )
        ewm = np.nan
        if len(visible) and visible.notna().all():
            ewm = visible.ewm(alpha=0.6, adjust=False).mean().iloc[-1]
        np.testing.assert_allclose(row.ewm_mean, ewm)


def test_poisoning_current_future_and_pending_values_cannot_change_output():
    """A pending extreme value cannot enter even through rolling roundoff."""
    frame = _panel(8).iloc[::2].reset_index(drop=True)
    cutoff = frame.ds.iloc[5]
    frame["available_at"] = frame.ds
    frame.loc[0, "available_at"] = cutoff
    kwargs = dict(rolling=[2], expanding=True, ewm=0.5, lags=[1, 4])
    baseline = lags.lag_features(frame, origin=cutoff, **kwargs)
    frame.loc[frame.available_at >= cutoff, "y"] = 1e16
    changed = lags.lag_features(
        frame, origin="2024-01-05T19:00:00-05:00", **kwargs
    )
    pd.testing.assert_frame_equal(baseline, changed, check_exact=True)
    full = lags.lag_features(frame, **kwargs)
    pd.testing.assert_frame_equal(
        baseline, full[full.ds <= cutoff], check_exact=True
    )
    assert baseline.ds.max() == cutoff
    assert baseline.expanding_mean.isna().all()
    assert np.isfinite(full.expanding_mean.iloc[6])
    np.testing.assert_allclose(
        baseline.rolling_std_2.iloc[-1], frame.y.iloc[3:5].std()
    )


def test_nanosecond_release_boundary_and_csv_suffix(tmp_path):
    """Release strictly before issuance, including a sub-second calendar."""
    path = tmp_path / "small.csv"
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=5, freq="10ns"),
            "y": [10, 20, 30, None, None],
        }
    )
    frame["available_at"] = frame.ds + pd.to_timedelta(
        [9, 10, 9, 0, 0], unit="ns"
    )
    frame.to_csv(path, index=False)
    actual = lags.lag_features(path, freq="10ns", lags=(1, 2), rolling=(2,))
    assert actual.ds.tolist() == frame.ds.iloc[:4].tolist()
    np.testing.assert_allclose(actual.lag1, [np.nan, 10, np.nan, 30])
    np.testing.assert_allclose(actual.lag2, [np.nan, np.nan, 10, 20])
    np.testing.assert_allclose(
        actual.rolling_mean_2, [np.nan, np.nan, np.nan, 25]
    )


def test_empty_history_and_partial_warmup():
    """Insufficient history produces NaNs, including at the first instant."""
    frame = _panel(3)
    initial = lags.lag_features(frame, origin=frame.ds.iloc[0], expanding=True)
    assert initial.shape == (2, 6)
    assert initial.iloc[:, 2:].isna().all().all()
    result = lags.lag_features(frame, lags=(), ewm=1, rolling=(7,))
    assert result.rolling_std_7.isna().all()
    np.testing.assert_allclose(result.ewm_mean.iloc[1:4], frame.y.iloc[1::2])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lags": 7},
        {"lags": "7"},
        {"lags": [0]},
        {"lags": [False]},
        {"lags": [2, 2]},
        {"lags": []},
        {"rolling": [1]},
        {"rolling": [3.0]},
        {"rolling": [3, 3]},
        {"num_threads": True},
        {"num_threads": -1},
        {"expanding": 1},
        {"ewm": True},
        {"ewm": 0},
        {"ewm": np.nan},
        {"ewm": np.inf},
        {"ewm": 1.1},
        {"origin": 2},
        {"origin": "2023-12-31"},
        {"origin": "2025-01-01"},
        {"origin": "invalid"},
    ],
)
def test_invalid_options(kwargs):
    """Reject problematic parameters before calculating features."""
    with pytest.raises(ValueError):
        lags.lag_features(_panel(), **kwargs)


def test_guard_overflow():
    """Reject numerical overflow in eligible windows."""
    frame = _panel(3)
    frame["y"] = [1e200, 1e200, -1e200, -1e200, 1e200, 1e200]
    with pytest.raises(ValueError, match="rescale"):
        lags.lag_features(frame, rolling=(2,))
