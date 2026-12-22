# SPDX-License-Identifier: SUL-1.0
"""Regression tests for component windows and their release timestamps."""

import operator

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.components import Components
from falak_ml.forecast.panel import prepare
from falak_ml.forecast.window import WindowTransform, window_transform

_DATES = pd.date_range("2025-04-01", periods=17)
_LAG = WindowTransform("prev", lt.Lag(1))


def _paths():
    """Generate independent samples with late and out-of-order publications."""
    rng = np.random.default_rng(100)
    values = rng.normal(size=(17, 2, 3))
    delays = rng.integers(1, 10**15, size=(17, 2)).astype("timedelta64[ns]")
    release = _DATES.to_numpy("datetime64[ns]")[:, None] + delays
    return Components(
        values,
        dates=_DATES,
        components=["west", "east"],
        available_at=release,
        static=pd.DataFrame({"region": [8, 4]}, index=["west", "east"]),
    )


def _ewm(values):
    result = values[0]
    for value in values[1:]:
        result = 0.75 * result + 0.25 * value
    return result


@pytest.mark.parametrize(
    "spec,period,width,minimum,independent",
    [
        (lt.RollingMean(4), 1, 4, 4, np.mean),
        (lt.RollingSum(7, 1), 1, 7, 1, np.sum),
        (lt.RollingMin(2), 1, 2, 2, np.min),
        (lt.RollingMax(1), 1, 1, 1, np.max),
        (lt.RollingQuantile(0.3, 6, 1), 1, 6, 1, lambda v: np.quantile(v, 0.3)),
        (lt.SeasonalRollingStd(3, 4, 1), 3, 4, 2, lambda v: np.std(v, ddof=1)),
        (lt.SeasonalRollingSum(2, 3), 2, 3, 3, np.sum),
        (lt.ExpandingMean(), 1, 17, 1, np.mean),
        (lt.ExpandingQuantile(0.3), 1, 17, 1, lambda v: np.quantile(v, 0.3)),
        (lt.SeasonalExpandingSum(4), 4, 17, 1, np.sum),
        (lt.SeasonalExpandingStd(5), 5, 17, 2, lambda v: np.std(v, ddof=1)),
        (lt.ExponentiallyWeightedMean(0.25), 1, 17, 1, _ewm),
        (lt.ExponentiallyWeightedMean(1), 1, 1, 1, np.mean),
        (lt.SeasonalRollingMean(2**60, 2**60, 1), 1, 1, 1, np.mean),
        (lt.SeasonalExpandingMax(2**60), 1, 1, 1, np.max),
    ],
)
def test_paths(spec, period, width, minimum, independent):
    """Check values and latest release against a direct per-sample loop."""
    source = _paths()
    output = window_transform(source, WindowTransform("feature", spec, lag=2))
    start = 2 + (minimum - 1) * period
    assert output.dates.equals(_DATES[start:])
    values = source.to_array()
    releases = source.available_at.to_numpy()
    for step in range(start, len(_DATES)):
        positions = list(range(step - 2, -1, -period))[:width][::-1]
        expected = np.apply_along_axis(independent, 0, values[positions])
        latest = np.maximum(
            _DATES[step].to_datetime64(), releases[positions].max(axis=0)
        )
        np.testing.assert_allclose(output.to_array()[step - start], expected)
        np.testing.assert_array_equal(
            output.available_at.to_numpy()[step - start], latest
        )


def test_retention_and_order():
    """Shared warmup and component order include each static attribute."""
    source = _paths()
    first = WindowTransform(
        "max", lt.RollingMax(3), components=["east", "west"]
    )
    second = WindowTransform("min", lt.RollingMin(2), components=["west"])
    result = window_transform(source, first, second, keep="all")
    assert result.components == (
        "west",
        "east",
        "east__max",
        "west__max",
        "west__min",
    )
    assert result.static["region"].tolist() == [8, 4, 4, 8, 8]
    assert result.dates.equals(_DATES[3:])
    np.testing.assert_array_equal(
        result.to_array()[:, :2], source.to_array()[3:]
    )
    np.testing.assert_array_equal(
        result.available_at.to_numpy()[:, :2],
        source.available_at.to_numpy()[3:],
    )
    expected = source.to_array()[1:3, 0].min(axis=0)
    np.testing.assert_array_equal(result.to_array()[0, 4], expected)
    others = window_transform(source, second, keep="others")
    assert others.components == ("east", "west__min")
    assert window_transform(source, first, keep="others").components == (
        "east__max",
        "west__max",
    )
    assert tuple(source.static.index) == ("west", "east")


def test_nested_arithmetic_and_chained_releases():
    """Offsets on absolute lags and rolling leaves share the latest release."""
    source = _paths()
    difference = lt.Combine(
        lt.Lag(1), lt.Offset(lt.RollingMean(2), 1), operator.sub
    )
    request = WindowTransform("delta", difference, lag=2)
    result = window_transform(source, request)
    array = source.to_array()
    np.testing.assert_allclose(
        result.to_array(), array[3:-1] - (array[:-4] + array[1:-3]) / 2
    )
    times = source.available_at.to_numpy()
    expected = np.maximum.reduce([times[3:-1], times[:-4], times[1:-3]])
    expected = np.maximum(expected, _DATES.to_numpy()[4:, None])
    np.testing.assert_array_equal(result.available_at.to_numpy(), expected)
    chained = window_transform(result, _LAG)
    np.testing.assert_array_equal(chained.to_array(), result.to_array()[:-1])
    np.testing.assert_array_equal(
        chained.available_at.to_numpy(),
        np.maximum(expected[:-1], _DATES.to_numpy()[5:, None]),
    )
    assert chained.components == ("west__delta__prev", "east__delta__prev")


def test_cutoff_and_nanos():
    """No rounded nanoseconds, skipped gaps, or use of unseen current data."""
    stamps = _DATES.to_numpy("datetime64[ns]", copy=True)
    stamps[2] = stamps[8] + np.timedelta64(1, "ns")
    source = Components(np.arange(17), dates=_DATES, available_at=stamps)
    cutoff = stamps[2]
    result = window_transform(source, _LAG, as_of=cutoff)
    assert result.dates.equals(_DATES[1:3])
    earlier = window_transform(source, _LAG, keep="all", as_of=cutoff)
    assert earlier.dates.equals(_DATES[1:2])
    later = window_transform(
        source, _LAG, as_of=cutoff + np.timedelta64(1, "ns")
    )
    assert later.dates.equals(_DATES[1:9])
    assert later.available_at.to_numpy()[2, 0] == cutoff
    all_rows = window_transform(source, _LAG, as_of="2025-06-01T00:00:00Z")
    assert all_rows.dates.equals(_DATES[1:])
    with pytest.raises(ValueError, match="as_of"):
        window_transform(source, _LAG, as_of=pd.NaT)
    with pytest.raises(ValueError, match="prefix"):
        window_transform(source, _LAG, as_of=_DATES[1])


def test_expiration():
    """A late outlier must not alter later eligible values through rounding."""
    dates = _DATES[:8]
    stamps = dates.to_numpy("datetime64[ns]", copy=True)
    stamps[1] = stamps[7]
    request = WindowTransform("mean", lt.RollingMean(2))
    source = Components(
        [1, 1e200, 2, 3, 4, 5, 6, 7], dates=dates, available_at=stamps
    )
    result = window_transform(source, request)
    np.testing.assert_array_equal(
        result.available_at.to_numpy().ravel(), stamps[[7, 7, 4, 5, 6, 7]]
    )
    np.testing.assert_array_equal(
        result.to_array().ravel()[2:], [2.5, 3.5, 4.5, 5.5]
    )


def test_future_mutation():
    """Future observations do not enter prior calculations on any path."""
    source = _paths()
    values = source.to_array()
    values[10:] *= 1e50
    changed = source.with_values(values)
    requests = (
        WindowTransform("season", lt.SeasonalRollingQuantile(0.7, 2, 3)),
        WindowTransform("all", lt.ExpandingMean()),
        WindowTransform("weighted", lt.ExponentiallyWeightedMean(0.6)),
    )
    original = window_transform(source, *requests)
    updated = window_transform(changed, *requests)
    np.testing.assert_array_equal(
        original.to_array()[:6], updated.to_array()[:6]
    )
    assert not np.array_equal(original.to_array()[6:], updated.to_array()[6:])


def test_panel():
    """Only labeled dates are present and future covariates are excluded."""
    frame = pd.DataFrame(
        {
            "ds": _DATES,
            "y": [*range(16), None],
            "holiday": 9,
            "known_at": _DATES[0],
        }
    )
    result = window_transform(prepare(frame, known=["holiday"]), _LAG)
    assert result.dates.equals(_DATES[1:-1])
    np.testing.assert_array_equal(result.to_array().ravel(), np.arange(15))
    np.testing.assert_array_equal(
        result.available_at.to_numpy().ravel(), _DATES.to_numpy()[1:-1]
    )


def test_no_release_metadata():
    """No implicit publication times are invented for bare arrays."""
    source = Components(np.arange(17), dates=_DATES)
    assert window_transform(source, _LAG).available_at is None
    with pytest.raises(ValueError, match="available_at"):
        window_transform(source, _LAG, as_of=_DATES[5])


def test_division_by_unpublished_zero():
    """Unpublished rows past the requested prefix cannot trigger errors."""
    source = Components(
        [1, 2, 0, 4, 8], dates=_DATES[:5], available_at=_DATES[:5]
    )
    ratio = WindowTransform(
        "ratio", lt.Combine(lt.Lag(2), lt.Lag(1), operator.truediv)
    )
    result = window_transform(source, ratio, as_of=_DATES[3])
    assert result.to_array().item() == 0.5
    with pytest.raises(ValueError, match="zero denominator"):
        window_transform(source, ratio)
    huge = source.with_values(np.full(source.shape, 1e308))
    with pytest.raises(ValueError, match="Nonfinite"):
        window_transform(huge, WindowTransform("sum", lt.RollingSum(2)))


@pytest.mark.parametrize("name", ["", " ", " x", "a\nb", 1])
def test_name(name):
    """Insist on usable suffixes."""
    with pytest.raises(ValueError, match="name"):
        WindowTransform(name, lt.Lag(1))


@pytest.mark.parametrize("selection", ["east", {"east"}, {"east": 1}, 1])
def test_selection(selection):
    """Component order must be unambiguous."""
    with pytest.raises(ValueError, match="ordered"):
        WindowTransform("x", lt.Lag(1), components=selection)


@pytest.mark.parametrize(
    "requests",
    [
        (),
        (lt.Lag(1),),
        (_LAG, _LAG),
        (WindowTransform("x", lt.Lag(1), components=[]),),
        (WindowTransform("x", lt.Lag(1), components=["north"]),),
        (WindowTransform("x", lt.Lag(1), components=["east", "east"]),),
        (WindowTransform("x", lt.Offset(lt.Lag(1), -1)),),
        (WindowTransform("x", lt.RollingMean(4), lag=0),),
        (WindowTransform("x", lt.ExpandingMax(), lag=True),),
        (WindowTransform("x", lt.SeasonalRollingSum(8, 3)),),
        (WindowTransform("x", lt.ExponentiallyWeightedMean(0)),),
        (WindowTransform("x", np.sum),),
    ],
)
def test_rejections(requests):
    """Reject invalid requests, collisions, short data, and nonpositive lags."""
    with pytest.raises(ValueError):
        window_transform(_paths(), *requests)


def test_keep():
    """Reject unsupported retention modes and duplicate output IDs."""
    with pytest.raises(ValueError, match="keep"):
        window_transform(_paths(), _LAG, keep="other")
    with pytest.raises(ValueError, match="keep"):
        window_transform(_paths(), _LAG, keep=np.array(["all"]))
    source = Components(
        np.ones((17, 2)), dates=_DATES, components=["n", "n__prev"]
    )
    with pytest.raises(ValueError):
        window_transform(source, _LAG, keep="all")
