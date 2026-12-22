# SPDX-License-Identifier: SUL-1.0
"""Check local clock covariates on aligned UTC panels and forecast windows."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _series(start="2024-01-01", freq="D", count=4):
    """Create a single panel with deterministic labels."""
    dates = pd.date_range(start, periods=count, freq=freq, unit="ns")
    return pd.DataFrame({"ds": dates, "y": np.arange(count, dtype=float)})


@pytest.mark.parametrize(
    ("freq", "first"),
    [
        ("YS", "year"),
        ("QS-MAR", "quarter"),
        ("MS", "month"),
        ("SME", "day"),
        ("W-MON", "day"),
        ("2D", "weekday"),
        ("B", "weekday"),
        ("bh", "hour"),
        ("h", "hour"),
        ("15min", "minute"),
        ("s", "second"),
        ("ms", "millisecond"),
        ("us", "microsecond"),
        ("ns", "nanosecond"),
    ],
)
def test_default_features_by_frequency(freq, first):
    """Calendar frequency choices match those supported by calendar_lags."""
    data = _series(freq=freq)
    result = forecast.time_features(
        data, freq=freq, encoding="continuous", horizon=3
    )
    assert isinstance(result, forecast.TimeFeatures)
    assert result.freq == freq
    assert result.known[0] == f"time_{first}"
    assert len(result.frame) == 7
    assert result.frame.y.isna().sum() == 3
    assert np.isfinite(result.frame[list(result.known)]).all().all()
    assert result.frame.ds.tolist() == _series(freq=freq, count=7).ds.tolist()


def test_calendar_units_and_aliases():
    """Centered features use fixed denominators and zero-based quarters."""
    data = _series(freq="QS")
    result = forecast.time_features(
        data,
        freq="QS",
        features=(
            "quarter_of_year",
            "day_of_week",
            "week_of_year",
            "is_weekend",
        ),
        encoding="continuous",
    )
    assert result.known == (
        "time_quarter",
        "time_weekday",
        "time_week",
        "time_weekend",
    )
    np.testing.assert_allclose(
        result.frame.time_quarter, np.arange(4) / 3 - 0.5
    )
    assert result.frame.loc[0, "time_weekday"] == -0.5
    assert result.frame.loc[0, "time_week"] == -0.5
    assert not result.frame.time_weekend.any()


@pytest.mark.parametrize(
    ("start", "feature", "period"),
    [
        ("2024-02-29", "day", 29),
        ("2023-02-28", "day", 28),
        ("2024-12-31", "dayofyear", 366),
        ("2023-12-31", "dayofyear", 365),
        ("2021-01-03", "week", 53),
        ("2022-01-02", "week", 52),
    ],
)
def test_cycle_boundary(start, feature, period):
    """The final position is exactly one step away from the next cycle."""
    frame = forecast.time_features(_series(start), features=(feature,)).frame
    expected = [-2 * np.pi / period, 0]
    np.testing.assert_allclose(
        frame[f"time_{feature}_sin"][:2], np.sin(expected), atol=1e-14
    )
    np.testing.assert_allclose(
        frame[f"time_{feature}_cos"][:2], np.cos(expected), atol=1e-14
    )


@pytest.mark.parametrize("freq", ["D", "BMS", "BQE-DEC", "7h"])
def test_first_and_last_days_follow_pandas(freq, tmp_path):
    """Give the pandas attributes of plain dates at every frequency."""
    names = (
        "is_month_start",
        "is_month_end",
        "is_quarter_start",
        "is_quarter_end",
        "is_year_start",
        "is_year_end",
        "days_in_month",
    )
    data = _series("2023-12-29", freq=freq, count=150)
    result = forecast.time_features(data, freq=freq, features=names)
    # Without a frequency pandas reports calendar days, not business days.
    dates = pd.DatetimeIndex(data["ds"].to_numpy())
    assert result.known == tuple(
        "time_" + name.removeprefix("is_") for name in names
    )
    for name, column in zip(names, result.known):
        expected = np.asarray(getattr(dates, name), dtype=float)
        np.testing.assert_array_equal(result.frame[column], expected)
    encoder = forecast.SequentialEncoder(calendar=names, scale=False)
    fitted = encoder.fit(data, freq=freq)
    fitted.save(tmp_path / "calendar.json")
    restored = forecast.FittedEncoder.load(tmp_path / "calendar.json")
    pd.testing.assert_frame_equal(
        restored.transform(data)[list(result.known)],
        result.frame[list(result.known)],
    )


def test_unknown_fields_list_the_choices():
    """Name every field and the way to use a function of the date."""
    with pytest.raises(ValueError) as unknown:
        forecast.time_features(_series(), features=["moon_phase"])
    for name in ("quarter", "weekend", "month_end", "days_in_month"):
        assert name in str(unknown.value)
    for feature in ("moon_phase", lambda stamp: stamp.day == 15):
        with pytest.raises(ValueError, match="own function.*known_at"):
            forecast.time_features(_series(), features=[feature])


def test_fall_back_uses_two_distinct_utc_timestamps():
    """A local clock may repeat even though UTC has no duplicate keys."""
    data = _series("2023-11-05 04:00", freq="h")
    zone = "America/New_York"
    data["ds"] = data.ds.dt.tz_localize("UTC").dt.tz_convert(zone)
    frame = forecast.time_features(
        data,
        freq="h",
        timezone=zone,
        features=("hour_of_day", "utc_offset", "weekend"),
        encoding="continuous",
    ).frame
    assert frame.ds.is_unique and frame.ds.dt.tz is None
    assert frame.time_weekend.all()
    assert frame.time_utc_offset.tolist() == [-240, -240, -300, -300]
    np.testing.assert_allclose((frame.time_hour + 0.5) * 23, [0, 1, 1, 2])


def test_spring_forward_extends_each_series_and_keeps_release_times():
    """Skip missing local hours across the forecast boundary."""
    data = _series("2024-03-10 03:00", freq="h")
    data["available_at"] = data.ds + np.timedelta64(90, "m")
    panel = pd.concat([data.assign(unique_id=key) for key in (2, 1)])
    original = panel.copy()
    result = forecast.time_features(
        panel,
        freq="h",
        timezone="America/New_York",
        horizon=3,
        features=("hour",),
    )
    pd.testing.assert_frame_equal(panel, original)
    assert result.frame.unique_id.tolist() == ["1"] * 7 + ["2"] * 7
    for _, frame in result.frame.groupby("unique_id"):
        assert frame.available_at[:4].tolist() == data.available_at.tolist()
        assert frame.available_at[4:].isna().all()
        assert frame.known_at.eq(data.ds.min()).all()
        phase = 2 * np.pi * np.array([22, 23, 0, 1, 3, 4, 5]) / 24
        np.testing.assert_allclose(frame.time_hour_cos, np.cos(phase))
    prepared = forecast.prepare(
        result.frame, freq=result.freq, known=result.known
    )
    history, future = prepared.window(prepared.next_date, 3)
    assert len(history) == 6 and len(future) == 8
    assert future.ds.min() == data.ds.max()


def test_known_features_remain_subject_to_publication_cutoff():
    """A planned discount released at origin cannot be used for that origin."""
    data = _series(count=8)
    data["discount"] = np.arange(len(data)) / 10
    data["known_at"] = data.ds.iloc[0]
    data.loc[6:, "y"] = np.nan
    data.loc[7, "known_at"] = data.ds.iloc[6]
    options = {"known": ("discount",), "features": ("dow",)}
    with pytest.raises(ValueError, match="known covariates"):
        forecast.time_features(data, **options, horizon=3)
    result = forecast.time_features(data.iloc[::-1], **options, horizon=1)
    assert result.known == ("discount", "time_weekday_sin", "time_weekday_cos")
    pd.testing.assert_series_equal(result.frame.known_at, data.known_at)
    pd.testing.assert_series_equal(result.frame.discount, data.discount)
    panel = forecast.prepare(result.frame, known=result.known)
    panel.window(panel.next_date, 1)
    with pytest.raises(ValueError, match="strictly before origin"):
        panel.window(panel.next_date, 2)


def test_run_uses_known_features_and_cannot_see_future_labels():
    """The same calendar can be used for rolling validation and prediction."""
    data = _series(count=60)
    data["unreleased"] = data.y.shift(-1)
    inputs = forecast.time_features(data, horizon=3)
    assert "unreleased" not in inputs.frame
    altered = data.copy()
    altered.loc[58:, "y"] = 1e6
    changed = forecast.time_features(altered, horizon=3)
    pd.testing.assert_frame_equal(
        inputs.frame.drop(columns="y"), changed.frame.drop(columns="y")
    )

    def run(calendar):
        return forecast.run(
            calendar.frame,
            {"ridge": forecast.regression(calendar=False)},
            freq=calendar.freq,
            known=calendar.known,
            horizon=3,
            windows=2,
            level=None,
            select=False,
            ensemble=False,
        )

    result = run(inputs)
    pd.testing.assert_series_equal(
        result.backtest.prediction, run(changed).backtest.prediction
    )
    assert len(result.future) == 3
    assert np.isfinite(result.future.prediction).all()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"features": []}, "features"),
        ({"features": "year"}, "features"),
        ({"features": [3]}, "feature names"),
        ({"features": ["typo"]}, "Unknown calendar"),
        ({"features": ["weekday", "dayofweek"]}, "Duplicate calendar"),
        ({"timezone": "No/Such_Zone"}, "IANA timezone"),
        ({"encoding": "typo"}, "encoding"),
        ({"horizon": 0}, "horizon"),
        ({"horizon": True}, "horizon"),
    ],
)
def test_invalid_requests(options, message):
    """Invalid inputs should fail before producing a partial feature panel."""
    with pytest.raises(ValueError, match=message):
        forecast.time_features(_series(), **options)


def test_column_collision_and_utc_gaps():
    """Do not overwrite existing data or extend a panel with a missing label."""
    with pytest.raises(ValueError, match="already exist"):
        forecast.time_features(_series().assign(time_weekday_sin=0))
    with pytest.raises(ValueError, match="dense calendar"):
        forecast.time_features(_series().drop(index=1))


def test_all_rows_preserves_future_dates_and_isolates_edits():
    """Panel access cannot change future covariates during validation."""
    data = forecast.time_features(_series(), horizon=2)
    panel = forecast.prepare(data.frame, known=data.known)
    rows = panel.all_rows
    assert len(rows) == 6
    assert rows.y.isna().sum() == 2
    assert len(panel.frame) == 4
    rows.loc[0, "y"] = -123.0
    rows.loc[5, "known_at"] = panel.next_date
    rows.loc[5, "time_weekday_sin"] = -123.0
    pd.testing.assert_frame_equal(panel.all_rows, data.frame, check_like=True)
    panel.window(panel.next_date, 2)


def test_local_time_range_checked_even_without_an_offset_feature():
    """A local timestamp below the nanosecond limit must never wrap."""
    data = pd.DataFrame({"ds": [pd.Timestamp.min], "y": [1.0]})
    with pytest.raises(ValueError, match="timestamp range"):
        forecast.time_features(
            data, freq="ns", features=("day",), timezone="America/New_York"
        )
