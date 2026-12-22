# SPDX-License-Identifier: SUL-1.0
"""Per-lag covariate expressions preserve their exact input vintages."""

import operator

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt


def _panel() -> pd.DataFrame:
    """Two series on the same calendar with different measurement values."""
    dates = pd.date_range("2026-01-01", periods=12)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 12),
            "ds": np.tile(dates.to_numpy(dtype="datetime64[ns]"), 2),
            "price": np.arange(24),
        }
    )


def _requests() -> lt.Requests:
    return {
        2: [
            lt.RollingMean(3, min_samples=2),
            lt.SeasonalRollingSum(2, 2),
            lt.ExponentiallyWeightedMean(1),
            lt.Combine(lt.Lag(2), lt.Lag(3), operator.truediv),
            lt.Offset(lt.Lag(2), 2),
        ],
        3: [
            lt.ExpandingMean(),
            lt.RollingMean(3, min_samples=2),
            lt.ExponentiallyWeightedMean(0.5),
            lt.Combine(lt.RollingMean(3), lt.Lag(3), np.maximum),
        ],
    }


def test_matches_target_transforms() -> None:
    panel = _panel().sample(frac=1, random_state=42)
    actual = forecast.transform_exog(
        panel, lags=(), lag_transforms=_requests(), horizon=1
    )
    reference = forecast.lag_features(
        panel.rename(columns={"price": "y"}),
        lags=(),
        lag_transforms=_requests(),
    )
    for key in reference.columns:
        if key not in ("unique_id", "ds"):
            np.testing.assert_allclose(actual[f"price_{key}"], reference[key])


def test_delayed_vintages() -> None:
    panel = _panel()
    panel["price_known_at"] = panel.ds
    late = pd.Timestamp("2026-02-03T00:00:00.000000001")
    panel.loc[1, "price_known_at"] = late
    result = forecast.transform_exog(
        panel, lags=(2,), lag_transforms=_requests(), horizon=2
    )
    mean = "price_rolling_mean_lag2_window_size3_min_samples2"
    assert result.loc[3, mean] == 0.5
    assert result.loc[5, f"{mean}_known_at"] == late
    assert result.loc[6, f"{mean}_known_at"] == panel.ds[4]
    seasonal = "price_seasonal_rolling_sum_lag2_season_length2_window_size2"
    assert result.loc[4, f"{seasonal}_known_at"] == panel.ds[2]
    assert result.loc[5, f"{seasonal}_known_at"] == late
    ratio = "price_lag2_truediv_lag3"
    assert pd.isna(result.loc[3, ratio])
    assert pd.isna(result.loc[3, f"{ratio}_known_at"])
    assert result.loc[4, ratio] == 2
    assert result.loc[4, f"{ratio}_known_at"] == late
    ewm = "price_exponentially_weighted_mean_lag"
    assert result.loc[7, f"{ewm}2_alpha1.0_known_at"] == panel.ds[5]
    assert result.loc[7, f"{ewm}3_alpha0.5_known_at"] == late
    assert result.loc[13, "price_lag4"] == 9
    assert result.loc[13, "known_at"] == late
    assert result.loc[27, "known_at"] == panel.ds[23]


def test_excludes_expired_values_during_rounding() -> None:
    panel = _panel()
    panel["known_at"] = panel.ds
    panel.loc[0, "known_at"] += pd.Timedelta(60, "D")
    panel["price"] = panel.price.astype(float)
    panel.loc[0, "price"] = 1e30
    result = forecast.transform_exog(
        panel, lags=(), lag_transforms={1: [lt.RollingMean(3)]}
    )
    assert result.loc[4, "price_rolling_mean_lag1_window_size3"] == 2
    assert result.loc[4, "known_at"] == panel.ds[3]


def test_polars_matches_nanosecond_vintages() -> None:
    pl = pytest.importorskip("polars")
    panel = _panel()
    panel["tax"] = panel.price + 10
    panel["price_known_at"] = panel.ds + pd.to_timedelta(
        np.arange(24)[::-1], unit="ns"
    )
    panel.loc[2, "price_known_at"] += pd.Timedelta(20, "D")
    source = panel.sample(frac=1, random_state=32)
    args = dict(lags=(), lag_transforms=_requests(), horizon=2)
    expected = forecast.transform_exog(source, **args)
    frame = pl.DataFrame({k: s.to_numpy() for k, s in source.items()})
    actual = forecast.transform_exog_polars(frame.lazy(), **args)
    for key in expected.columns:
        if key.endswith("known_at") or key in ("ds", "unique_id"):
            np.testing.assert_array_equal(actual[key].to_numpy(), expected[key])
        else:
            np.testing.assert_allclose(actual[key].to_numpy(), expected[key])


def test_polars_preserves_integer_publication_times() -> None:
    pl = pytest.importorskip("polars")
    base = 2**55
    stamps = [base + k for k in (7, 3, 4, 5)]
    frame = pl.DataFrame({"ds": range(4), "x": range(4), "known_at": stamps})
    result = forecast.transform_exog_polars(
        frame,
        lags=(),
        lag_transforms={2: [lt.RollingMean(2)]},
        freq=1,
        horizon=2,
    )
    assert result["known_at"].to_list() == [None] * 3 + [stamps[0], *stamps[2:]]


@pytest.mark.parametrize(
    "transform",
    [
        lt.Offset(lt.RollingSum(2), -2),
        lt.Combine(lt.Lag(1), lt.RollingSum(2), operator.add),
    ],
)
def test_extension_checks_shortest_operand(transform) -> None:
    with pytest.raises(ValueError, match="shortest feature delay"):
        forecast.transform_exog(
            _panel(), lags=(), lag_transforms={3: [transform]}, horizon=2
        )


def test_duplicate_lags() -> None:
    with pytest.raises(ValueError, match="Duplicate lag"):
        forecast.transform_exog(_panel(), lag_transforms={2: [lt.Lag(1)]})
