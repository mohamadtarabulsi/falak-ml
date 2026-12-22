# SPDX-License-Identifier: SUL-1.0
"""Numerical and point-in-time checks for paired scenario summaries."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml.forecast import Components

_DATES = pd.date_range("2025-01-01", periods=5)
_LIMIT = np.finfo(float).max


def _draws():
    """Returns five days at two locations with different delays."""
    data = np.arange(40, dtype=float).reshape(5, 2, 4) ** 2
    delays = np.array([[1, 0], [0, 7], [0, 0], [8, 0], [0, 0]])
    return Components(
        data,
        dates=_DATES,
        components=["west", "east"],
        available_at=_DATES.to_numpy()[:, None]
        + delays.astype("timedelta64[D]"),
        static=pd.DataFrame({"zone": [2, 1]}, index=["west", "east"]),
    )


@pytest.mark.parametrize("axis", ["time", "component", "sample"])
@pytest.mark.parametrize(
    "method,reference,options",
    [
        ("sum", np.sum, {}),
        ("mean", np.mean, {}),
        ("median", np.median, {}),
        ("min", np.min, {}),
        ("max", np.max, {}),
        ("std", np.std, {"ddof": 1}),
        ("var", np.var, {}),
        ("quantile", np.quantile, {"q": 0.8}),
        ("skew", stats.skew, {}),
        ("kurtosis", stats.kurtosis, {}),
    ],
)
def test_reductions_match_independent_reference(
    axis, method, reference, options
):
    """Every reduction keeps singleton axes labeled and other axes intact."""
    draws = _draws()
    dim = ["time", "component", "sample"].index(axis)
    result = getattr(draws, method)(axis=axis, **options)
    expected = reference(draws.to_array(), axis=dim, keepdims=True, **options)
    np.testing.assert_allclose(result.to_array(), expected, atol=1e-13)
    releases = draws.available_at.to_numpy()
    if dim != 2:
        releases = releases.max(axis=dim, keepdims=True)
    np.testing.assert_array_equal(result.available_at, releases)
    assert result.dates.equals(_DATES[-1:] if dim == 0 else _DATES)
    if dim == 1:
        assert result.components == ("aggregate",)
        assert result.static is None
    else:
        assert result.components == draws.components
        pd.testing.assert_frame_equal(result.static, draws.static)


def test_weekly_total_preserves_path_pairing_across_stores_and_days():
    """Each of two paths contains one sale at exactly one store."""
    values = np.zeros((7, 2, 2))
    values[0, 0, 0] = values[6, 1, 1] = 100
    draws = Components(
        values,
        dates=pd.date_range("2025-01-01", periods=7),
        components=["a", "b"],
    )
    total = draws.sum(axis="component").sum(axis="time")
    np.testing.assert_array_equal(total.to_array(), [[[100, 100]]])
    assert total.available_at is None
    assert total.quantile(0.95).to_array().item() == 100
    assert draws.quantile(0.95).to_array().sum() == 190
    assert total.sum().to_array().item() == 200


def test_overflow_safe_interpolation_and_mean():
    """Handle extreme, opposite and subnormal observations in one call."""
    tiny = np.nextafter(0.0, 1.0)
    draws = Components(
        [[_LIMIT, _LIMIT], [-_LIMIT, _LIMIT], [tiny, tiny]],
        dates=_DATES[:3],
        axes=["time", "sample"],
    )
    for result in (draws.mean(), draws.median()):
        np.testing.assert_array_equal(
            result.to_array().ravel(), [_LIMIT, 0, tiny]
        )
    assert draws.quantile(0.25).to_array()[1, 0, 0] == -_LIMIT / 2
    assert draws.quantile(0.75).to_array()[1, 0, 0] == _LIMIT / 2
    assert draws.std().to_array()[1, 0, 0] == _LIMIT
    with pytest.raises(ValueError, match="finite"):
        draws.var()


@pytest.mark.parametrize("axis", ["date", 1, None, ["time"]])
def test_reject_ambiguous_axes(axis):
    """Positional arguments must not silently select the wrong dimension."""
    with pytest.raises(ValueError, match="axis"):
        _draws().sum(axis=axis)


def test_validate_shape_and_dispersion_on_selected_axis():
    """A constant axis has undefined higher standardized moments."""
    daily = Components([1, 2, 3, 4, 5], dates=_DATES)
    for method in (daily.skew, daily.kurtosis):
        with pytest.raises(ValueError, match="nonconstant"):
            method()
    for ddof in (5, -1, True, 3.5):
        with pytest.raises(ValueError, match="ddof"):
            daily.std(ddof=ddof, axis="time")
    assert daily.var(ddof=3, axis="time").to_array().item() == 5


def test_running_total_releases_and_static():
    """A delay affects every subsequent prefix in its own series."""
    draws = _draws()
    running = draws.cumsum()
    np.testing.assert_array_equal(
        running.to_array(), draws.to_array().cumsum(axis=0)
    )
    assert running.available_at["east"].tolist() == [
        _DATES[0],
        *([pd.Timestamp("2025-01-09")] * 4),
    ]
    assert running.available_at["west"].iloc[2] == _DATES[2]
    pd.testing.assert_frame_equal(running.static, draws.static)
    assert running.components == draws.components
    assert running.dates.equals(draws.dates)


def test_repeated_seasonal_differences_use_only_contributing_dates():
    """The delayed second and fourth dates do not affect the fifth."""
    draws = _draws()
    data = draws.to_array()
    result = draws.diff(2, periods=2)
    expected = data[4:] - 2 * data[2:3] + data[:1]
    np.testing.assert_array_equal(result.to_array(), expected)
    assert result.dates.equals(_DATES[4:])
    assert (result.available_at == _DATES[4]).all().all()
    pd.testing.assert_frame_equal(result.static, draws.static)
    assert draws.diff().available_at["east"].iloc[1] == pd.Timestamp(
        "2025-01-09"
    )


def test_irregular_calendar_row_operations_without_releases():
    """Differences and running sums use the given rows in order."""
    daily = Components([4, 11, 16], dates=_DATES[[0, 2, 3]])
    assert daily.diff().available_at is None
    np.testing.assert_array_equal(daily.diff().to_array().ravel(), [7, 5])
    assert daily.cumsum().available_at is None
    np.testing.assert_array_equal(
        daily.cumsum().to_array().ravel(), [4, 15, 31]
    )
    with pytest.raises(ValueError, match="freq"):
        daily.shift()
    with pytest.raises(ValueError, match="complete"):
        daily.shift(freq="D")


@pytest.mark.parametrize("order,lag", [(2, 3), (0, 1), (True, 1), (1, 0)])
def test_invalid_difference(order, lag):
    """Reject nonpositive or excessive row counts."""
    with pytest.raises(ValueError):
        _draws().diff(order, periods=lag)


def test_transforms_reject_unrepresentable_results():
    """Arithmetic cannot silently introduce infinities."""
    daily = Components([_LIMIT, _LIMIT, -_LIMIT], dates=_DATES[:3])
    for method in (daily.cumsum, daily.diff):
        with pytest.raises(ValueError, match="finite"):
            method()
    with pytest.raises(ValueError, match="finite"):
        daily.sum(axis="time")


def test_negative_shift_prevents_early_target_access_in_runner():
    """Labels shifted back one day still require the original publication."""
    future = Components([1, 2, 3, 4, 5], dates=_DATES).shift(-1)
    assert future.dates.equals(_DATES - pd.Timedelta(1, "D"))
    assert future.available_at.iloc[0, 0] == _DATES[1] - pd.Timedelta(1, "ns")
    history, bridge = future.to_panel().window(_DATES[2], 1)
    assert history["y"].tolist() == [1, 2]
    assert bridge["ds"].tolist() == _DATES[1:3].tolist()
    assert "y" not in bridge


def test_positive_shift_preserves_delays_and_clamps_early_releases():
    """Only a reading already published can be used on its new date."""
    draws = _draws()
    later = draws.shift(np.int64(2))
    np.testing.assert_array_equal(later.to_array(), draws.to_array())
    assert later.dates.equals(_DATES + pd.Timedelta(2, "D"))
    assert later.available_at["west"].iloc[0] == _DATES[2]
    assert later.available_at["east"].iloc[1] == pd.Timestamp("2025-01-09")
    pd.testing.assert_frame_equal(later.static, draws.static)
    pd.testing.assert_frame_equal(
        draws.shift(0).available_at, draws.available_at
    )


def test_anchored_calendar_and_short_series():
    """Monthly shifts respect February and need an explicit short calendar."""
    dates = pd.date_range("2024-01-01", periods=2, freq="MS")
    draws = Components([12, 8], dates=dates)
    with pytest.raises(ValueError, match="freq"):
        draws.shift()
    result = draws.shift(2, freq="MS")
    assert result.dates.equals(
        pd.date_range("2024-03-01", periods=2, freq="MS")
    )
    with pytest.raises(ValueError, match="range"):
        draws.shift(10**30, freq="MS")
    with pytest.raises(ValueError, match="range"):
        _draws().shift(-(10**30), freq="D")


@pytest.mark.parametrize("periods", [True, 1.5, np.timedelta64(2, "D")])
def test_invalid_shift(periods):
    """Reject durations and nonintegral labels."""
    with pytest.raises(ValueError, match="integer"):
        _draws().shift(periods)
