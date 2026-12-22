# SPDX-License-Identifier: SUL-1.0
"""Exercise lagged covariates and their publication cutoffs."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.exogenous import transform_exog


def _panel() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=9)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["b", "a"], len(dates)),
            "ds": np.tile(dates, 2),
            "temp": np.arange(18) / 2,
            "wind": np.arange(-9, 9),
        }
    ).sample(frac=1, random_state=5)


def test_matches_mlforecast() -> None:
    """Compare the shared point and window calculations with upstream."""
    upstream = pytest.importorskip("mlforecast.feature_engineering")
    transforms = pytest.importorskip("mlforecast.lag_transforms")
    panel = _panel()
    expected = upstream.transform_exog(
        panel,
        lags=[1, 3],
        lag_transforms={
            1: [transforms.RollingMean(3), transforms.ExpandingMean()]
        },
    )
    actual = transform_exog(
        panel, [1, 3], rolling=(3,), expanding=True, statistics=("mean",)
    )
    for key in ("unique_id", "ds"):
        np.testing.assert_array_equal(actual[key], expected[key])
    for name in ("temp", "wind"):
        for left, right in (
            ("lag1", "lag1"),
            ("lag3", "lag3"),
            ("rolling_mean_3", "rolling_mean_lag1_window_size3"),
            ("expanding_mean", "expanding_mean_lag1"),
        ):
            np.testing.assert_allclose(
                actual[f"{name}_{left}"], expected[f"{name}_{right}"]
            )


def test_unsorted_series_and_column_specific_dates() -> None:
    """Apply per-column overrides after sorting without mixing groups."""
    frame = _panel()
    frame["known_at"] = frame.ds.to_numpy() - np.timedelta64(1, "D")
    frame["wind_known_at"] = frame.ds.to_numpy() + np.timedelta64(1, "ns")
    frame.index = np.zeros(len(frame))
    original = frame.copy()
    result = transform_exog(frame, [1, 2], rolling=[3], horizon=1)
    pd.testing.assert_frame_equal(frame, original)
    assert set(result.unique_id) == {"a", "b"}
    assert pd.isna(result.wind_lag1[10])
    assert pd.isna(result.wind_lag1_known_at[10])
    assert result.temp_lag1[1] == 4.5
    assert result.temp_lag1[11] == 0
    assert result.temp_lag2_known_at[2] == pd.Timestamp("2024-12-31")
    assert pd.isna(result.known_at[2])
    assert result.wind_rolling_std_3[3] == 1
    assert result.known_at[3] == pd.Timestamp("2025-01-03 00:00:00.000000001")
    assert result.wind_rolling_mean_3[9] == 7
    assert "wind" not in result


def test_series_and_utc() -> None:
    """Allow unnamed and named Series with non-daily periods."""
    index = pd.date_range("2025-02-01", periods=5, freq="h", tz="Asia/Tokyo")
    values = pd.Series([2, 3, 4, 8, 10], index=index)
    actual = transform_exog(values, [2], freq="h", horizon=2)
    assert actual.unique_id.unique().tolist() == ["series"]
    assert actual.x_lag2.iloc[-1] == 10
    assert actual.known_at.iloc[-1] == pd.Timestamp("2025-01-31 19:00")
    assert actual.ds.iloc[-1] == pd.Timestamp("2025-01-31 21:00")
    named = transform_exog(values.rename("price"), freq="h")
    assert named.price_lag1.iloc[-1] == 8


@pytest.mark.parametrize("delayed", [True, False])
def test_offset_and_seasonal_windows(delayed: bool) -> None:
    """Check ordinary and out-of-order releases against explicit slices."""
    dates = pd.date_range("2025-03-01", periods=12)
    release = dates.to_series().reset_index(drop=True)
    if delayed:
        release.iloc[0] = dates[-1]
    frame = pd.DataFrame(
        {"ds": dates, "flow": np.arange(12), "known_at": release}
    )
    output = transform_exog(
        frame,
        (),
        rolling=[4],
        seasonal=[(3, 2)],
        statistics=("mean", "std", "min", "max", "sum"),
        quantiles=(0.25,),
        expanding=True,
        offset=2,
        ewm=0.5,
        horizon=2,
    )
    assert pd.isna(output.flow_expanding_std_known_at[2])
    assert output.flow_expanding_mean_known_at[2] == release[0]
    assert output.flow_ewm_mean[4] == 1.25
    assert output.flow_ewm_mean_known_at[4] == release[:3].max()
    assert pd.isna(output.known_at[8])
    for i in range(9, len(output)):
        subset = [i - 9, i - 6]
        assert output.flow_seasonal_mean_3_2[i] == np.mean(subset)
        assert output.flow_seasonal_sum_3_2[i] == sum(subset)
        assert output.flow_seasonal_min_3_2[i] == min(subset)
        assert output.flow_seasonal_max_3_2[i] == max(subset)
        assert (
            output.flow_seasonal_mean_3_2_known_at[i] == release[subset].max()
        )
        assert output["flow_seasonal_q0.25_3_2"][i] == np.quantile(subset, 0.25)
        trailing = range(i - 5, i - 1)
        assert output.flow_rolling_std_4[i] == pytest.approx(
            np.std(trailing, ddof=1)
        )
        assert output.known_at[i] == release[: i - 1].max()


def test_old_late_value_cannot_influence_available_rows() -> None:
    """Even rounding errors from an expired late value can leak data."""
    dates = pd.date_range("2025", periods=5)
    frame = pd.DataFrame(
        {"ds": dates, "x": [1e100, 2, 4, 8, 16], "known_at": dates}
    )
    frame.loc[0, "known_at"] = dates[-1]
    result = transform_exog(frame, rolling=(2,), ewm=1)
    assert result.known_at[2] == dates[-1]
    assert result.known_at[3] == dates[2]
    assert result.x_rolling_mean_2[3] == 3
    assert result.x_rolling_std_2[3] == pytest.approx(np.sqrt(2))
    assert result.x_ewm_mean[3] == 4


def test_feed_to_forecast_and_enforce_strict_release() -> None:
    """Carry release dates into backtests and live prediction."""
    dates = pd.date_range("2025-01-01", periods=50)
    traffic = pd.Series(np.arange(50), name="traffic", index=dates)
    features = transform_exog(traffic, (2,), horizon=2)
    labels = pd.DataFrame({"ds": dates, "y": 100 + np.arange(50)})
    frame = features.dropna().merge(labels, on="ds", how="left")
    models = {"ridge": forecast.regression()}
    options = dict(horizon=2, windows=2, known=["traffic_lag2"])
    result = forecast.run(frame, models, **options)
    assert result.future.ds.nunique() == 2
    assert result.future.prediction.notna().all()
    frame.loc[frame.ds == frame.ds.max(), "known_at"] = result.future.ds.min()
    with pytest.raises(ValueError, match="strictly before"):
        forecast.run(frame, models, **options)


@pytest.mark.parametrize(
    "options",
    [
        {"lags": []},
        {"lags": [1, 1]},
        {"horizon": True},
        {"horizon": -1},
        {"horizon": 1.5},
        {"horizon": 2},
        {"horizon": 2, "lags": (2,), "expanding": True},
        {"horizon": 3, "lags": (), "seasonal": [(2, 3)]},
        {"freq": "h"},
    ],
)
def test_bad_options(options) -> None:
    with pytest.raises(ValueError):
        transform_exog(_panel(), **options)


@pytest.mark.parametrize(
    "frame",
    [
        pd.Series([1.0, 2.0]),
        pd.Series(["x", "y"], index=pd.date_range("2025", periods=2)),
        pd.DataFrame({"ds": ["2025-01-01"]}),
        _panel().iloc[:-1],
        _panel().assign(y=1),
        _panel().assign(available_at="2025-01-01"),
        _panel().assign(known_at=pd.NaT),
        _panel().assign(wind_known_at="unknown"),
        _panel().assign(gust_known_at="2025-01-01"),
        _panel().assign(temp=np.inf),
        pd.concat([_panel(), _panel()]),
    ],
)
def test_bad_input(frame) -> None:
    with pytest.raises(ValueError):
        transform_exog(frame)
