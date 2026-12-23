# SPDX-License-Identifier: SUL-1.0
"""Calendar and trend checks against known future observations."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_recipes


def _predict(values, *, freq="D", h=18, **kwargs):
    """Generates predictions with interleaved, reverse-ordered input rows."""
    data = np.atleast_2d(values)
    count, size = data.shape
    dates = pd.date_range("2000", periods=size + h, freq=freq)
    history = pd.DataFrame(
        {
            "unique_id": np.repeat(np.arange(count), size),
            "ds": np.tile(dates[:size], count),
            "y": data.ravel(),
        }
    )
    future = pd.DataFrame(
        {
            "unique_id": np.tile(np.arange(count), h),
            "ds": np.repeat(dates[size:], count),
        }
    )
    model = forecast.model("fft", **kwargs)
    predictions = model(history.iloc[::-1], future, freq=freq)
    return predictions["prediction"].to_numpy().reshape(h, count).T


@pytest.mark.parametrize(
    ("freq", "size", "period", "field"),
    [
        ("D", 27, 7, "weekday"),
        ("h", 95, 24, "hour"),
        ("MS", 59, 12, "month"),
        ("ME", 59, 12, "month"),
        ("min", 239, 60, "minute"),
    ],
)
@pytest.mark.parametrize("automatic", [True, False])
def test_retains_first_matching_timestamp(freq, size, period, field, automatic):
    """The first forecast must use the matched row, including at phase zero."""
    signal = 5 + np.sin(2 * np.pi * np.arange(size + 18) / period)
    matches = "auto" if automatic else {field}
    actual = _predict(
        signal[:size], freq=freq, required_matches=matches, harmonics=1
    )
    np.testing.assert_allclose(actual[0], signal[size:], atol=1e-12)


def test_exactly_aligned_history_preserves_older_values():
    """No crop is needed when the first date is already in phase."""
    data = np.arange(14)
    actual = _predict(data, required_matches="weekday", harmonics=7)
    np.testing.assert_allclose(actual[0], np.resize(data, 18), atol=1e-12)


def test_auto_is_series_specific():
    """One panel can have weekly, constant and nonseasonal series."""
    rng = np.random.default_rng(15)
    rows = np.array(
        [
            np.sin(2 * np.pi * np.arange(27) / 7),
            np.ones(27),
            rng.normal(size=27),
        ]
    )
    actual = _predict(rows, required_matches=None, harmonics=15)
    np.testing.assert_allclose(actual[0], rows[0, 6:24], atol=1e-12)
    np.testing.assert_allclose(actual[1], 1)
    np.testing.assert_allclose(
        actual[2], _predict(rows[2], required_matches="auto", harmonics=15)[0]
    )


@pytest.mark.parametrize(
    ("freq", "period", "fields"),
    [
        ("2h", 12, ["hour"]),
        ("4h", 42, ["weekday", "hour"]),
        ("5h", 24, ["hour"]),
        ("8h", 3, ["hour"]),
        ("12h", 2, ["hour"]),
        ("15min", 96, ["hour", "minute"]),
        ("30min", 48, ["hour", "minute"]),
        ("60min", 24, ["hour"]),
        ("2D", 7, ["weekday"]),
        ("3MS", 4, ["month"]),
    ],
)
def test_auto_aligns_longer_steps(freq, period, fields):
    """The history ends halfway through a known cycle."""
    size = 5 * period + (period + 1) // 2
    phase = 2 * np.pi * (np.arange(size + 18) % period + 0.3) / period
    signal = 9 + 4 * np.sin(phase) + np.cos(2 * phase)
    options = dict(freq=freq, harmonics=size)
    auto = _predict(signal[:size], required_matches="auto", **options)
    np.testing.assert_allclose(auto[0], signal[size:])
    given = _predict(signal[:size], required_matches=fields, **options)
    np.testing.assert_array_equal(auto, given)
    # Version 0.7 repeated the history from its first date.
    old = _predict(
        signal[:size], required_matches="auto", legacy=True, **options
    )
    np.testing.assert_allclose(old[0], np.resize(signal[:size], 18))
    assert np.abs(old - auto).max() > 0.5


@pytest.mark.parametrize("freq", ["7D", "60D", "365D", "12MS"])
def test_auto_keeps_all_steps_of_whole_cycles(freq):
    """Every date has the same phase, so no part of the history has to go."""
    phase = 2 * np.pi * np.arange(78) / 12
    signal = 9 + np.arange(78) / 9 + 4 * np.sin(phase)
    options = dict(freq=freq, harmonics=20)
    auto = _predict(signal[:60], required_matches="auto", **options)
    np.testing.assert_array_equal(auto, _predict(signal[:60], **options))


def test_files_of_version_06_stay_unaligned():
    """Their settings lack legacy."""
    settings = dict(
        harmonics=20,
        detrend=False,
        trend=None,
        trend_poly_degree=3,
        required_matches="auto",
    )
    saved = {"name": "fft", "parameters": settings}
    loaded = _local_recipes.decode(saved)
    assert loaded == forecast.model("fft", legacy=True, **settings)
    assert _local_recipes.decode(_local_recipes.encode(loaded)) == loaded
    latest = forecast.model("fft", **settings)
    assert _local_recipes.decode(_local_recipes.encode(latest)) == latest
    assert latest != loaded


@pytest.mark.parametrize("freq", ["2D", "2h", "30min", "W-MON", "QS"])
def test_auto_does_not_apply_one_step_periods_to_other_offsets(freq):
    """Calendar heuristics only apply to a matching sampling frequency."""
    data = np.arange(27)
    actual = _predict(data, freq=freq, required_matches="auto")
    np.testing.assert_allclose(actual, _predict(data, freq=freq))


def test_polynomial_and_exponential_trends_continue_past_origin():
    """Fit both curves at different scales without looking at future values."""
    t = np.arange(48, dtype=float)
    polynomial = t**3 - 8 * t**2 - 17 * t + 20
    exponential = np.exp(0.1 * t)
    for trend, y in (("poly", polynomial), ("exp", exponential)):
        rows = np.stack([y, 1e-30 * y, 1e30 * y])
        actual = _predict(
            rows[:, :30], trend=trend, required_matches=["dayofweek"]
        )
        np.testing.assert_allclose(actual, rows[:, 30:], rtol=1e-10)


def test_detrends_before_alignment():
    """A cropped outlier still contributes to the full-history slope."""
    y = np.arange(19, dtype=float)
    y[0] = 45
    t = np.arange(37)
    line = np.polyval(np.polyfit(t[:19], y, 1), t)
    expected = line[19:] + np.resize(y[5:] - line[5:19], 18)
    for settings in (
        {"detrend": True},
        {"trend": "poly", "trend_poly_degree": 1},
    ):
        actual = _predict(
            y, harmonics=7, required_matches=["weekday"], **settings
        )
        np.testing.assert_allclose(actual[0], expected)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"trend": "unknown"}, "trend"),
        ({"trend": "exp"}, "strictly positive"),
        ({"trend": "poly", "trend_poly_degree": 5}, "smaller"),
        ({"trend": "poly", "trend_poly_degree": 0}, "trend_poly_degree"),
        ({"trend": "exp", "detrend": True}, "either"),
        ({"trend_poly_degree": 1}, "requires"),
        ({"required_matches": "unknown"}, "calendar fields"),
        ({"required_matches": ["month", 42]}, "calendar fields"),
        ({"required_matches": ["day", "month"]}, "matching calendar"),
        ({"required_matches": "weekday"}, "four observations"),
    ],
)
def test_invalid_specifications(options, message):
    """Rejects invalid fields, inconsistent options and unsupported fits."""
    with pytest.raises(ValueError, match=message):
        _predict(np.arange(5), **options)


def test_legacy_must_be_a_boolean():
    with pytest.raises(TypeError, match="legacy must be a boolean"):
        _predict(np.arange(9), legacy=1)


def test_nonfinite_extrapolation_fails_cleanly():
    """Extrapolation must not return infinity even with positive data."""
    with pytest.raises(ValueError, match="Nonfinite"):
        _predict([1e-250, 1, 1e25], trend="exp")
