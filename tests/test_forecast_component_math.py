# SPDX-License-Identifier: SUL-1.0
"""Release-safe arithmetic, label alignment and paired sample paths."""

import operator

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import Components, component_math

_DATES = pd.date_range("2024-01-01", periods=5)


def _series(values, **kwargs):
    """Build a deterministic daily component from one value per date."""
    return Components(values, dates=_DATES, **kwargs)


def test_late_operand_changes_panel_window():
    """The January 1 net amount only enters training after January 4."""
    gross = _series([12, 20, 32, 40, 50], available_at=_DATES)
    costs = _series([2, 5, 3, 8, 6], available_at=_DATES + pd.Timedelta(3, "D"))
    panel = (gross - costs).to_panel()
    with pytest.raises(ValueError, match="history"):
        panel.window(_DATES[3], 1)
    history, future = panel.window(_DATES[4], 1)
    assert history["y"].tolist() == [10]
    assert future["ds"].tolist() == _DATES[1:].tolist()
    assert "y" not in future
    pd.testing.assert_frame_equal(
        (costs + gross).available_at, costs.available_at
    )


def test_release_is_cellwise_after_matching_by_name():
    """Neither operand releases every cell first."""
    dates = _DATES[:2]
    static = pd.DataFrame({"city": ["NY", "LA"]}, index=["z", "a"])
    left = Components(
        [[5, 6], [7, 8]],
        dates=dates,
        components=["z", "a"],
        available_at=_DATES[[1, 0, 1, 4]].to_numpy().reshape(2, 2),
        static=static,
    )
    right = Components(
        [[5, 1], [7, 3]],
        dates=dates.tz_localize("UTC"),
        components=["a", "z"],
        available_at=_DATES[[3, 0, 2, 3]].to_numpy().reshape(2, 2),
        static=static,
    )
    combined = left - right
    np.testing.assert_array_equal(combined.to_wide(), [[4, 1], [4, 1]])
    pd.testing.assert_frame_equal(combined.static, left.static)
    np.testing.assert_array_equal(
        combined.available_at, _DATES[[1, 3, 3, 4]].to_numpy().reshape(2, 2)
    )
    assert combined.components == ("z", "a")
    np.testing.assert_array_equal(right.to_wide(), [[5, 1], [7, 3]])


@pytest.mark.parametrize(
    "operation", [operator.add, operator.sub, operator.mul, operator.truediv]
)
def test_constants_both_directions(operation):
    """Ordinary and NumPy scalar operations preserve the publication grid."""
    original = _series([1, 2, 3, 4, 5], available_at=_DATES)
    for constant in (5, np.float64(2)):
        forward = operation(original, constant)
        reverse = operation(constant, original)
        pd.testing.assert_frame_equal(
            forward.available_at, original.available_at
        )
        pd.testing.assert_frame_equal(
            reverse.available_at, original.available_at
        )
        np.testing.assert_array_equal(
            forward.to_array(), operation(original.to_array(), constant)
        )
        np.testing.assert_array_equal(
            reverse.to_array(), operation(constant, original.to_array())
        )


def test_explicit_release_defaults_respect_month_boundaries():
    """Monthly period ends can be later than the other source's release."""
    starts = pd.date_range("2024-01-01", periods=2, freq="MS")
    tracked = Components(
        [2, 3], dates=starts, available_at=["2024-02-02", "2024-02-12"]
    )
    basic = Components([5, 7], dates=starts)
    assert (basic + basic).available_at is None
    assert (2 * basic).available_at is None
    with pytest.raises(ValueError, match="freq"):
        _ = basic + tracked
    with pytest.raises(ValueError, match="freq"):
        component_math(basic, "+", tracked, freq="D")
    released = component_math(basic, "+", tracked, freq="MS")
    assert released.available_at["series"].tolist() == [
        pd.Timestamp("2024-02-02"),
        pd.Timestamp("2024-03-01") - pd.Timedelta(1, unit="ns"),
    ]
    default = component_math(basic, "*", 1, freq="MS")
    pd.testing.assert_frame_equal(
        default.to_panel(freq="MS").frame, basic.to_panel(freq="MS").frame
    )


@pytest.mark.parametrize("freq", ["D", "B", "ME", "2ns"])
def test_change_from_a_shifted_series_reads_the_frequency(freq):
    """A shift sets releases, so the original side needs the default ones."""
    dates = pd.date_range("2024-01-31", periods=9, freq=freq)
    series = Components(np.arange(9.0) ** 2, dates=dates)
    now, before = series.align(series.shift(3))
    change = now - before
    assert change.to_array().ravel().tolist() == [9, 15, 21, 27, 33, 39]
    pd.testing.assert_frame_equal(
        change.available_at,
        component_math(now, "-", before, freq=freq).available_at,
    )
    ends = pd.date_range(dates[3], periods=7, freq=freq)[1:]
    assert change.available_at["series"].tolist() == list(
        ends - pd.Timedelta(1, unit="ns")
    )


def test_irregular_dates_need_explicit_releases():
    """No default release exists where the calendar has a hole."""
    tracked = Components([1, 2, 3], dates=_DATES[:3], available_at=_DATES[:3])
    plain = Components([1, 2, 3], dates=_DATES[:3])
    keep = [0, 1, 3]
    late = Components([1, 2, 3], dates=_DATES[keep], available_at=_DATES[keep])
    assert (plain - plain).available_at is None
    assert (tracked - plain).available_at is not None
    with pytest.raises(ValueError, match="Supply freq"):
        _ = late - Components([1, 2, 3], dates=_DATES[keep])


def test_sample_pairing_and_explicit_broadcast():
    """Discount all paths or divide paired paths without a cross product."""
    dates = _DATES[:2]
    draws = Components([[[1, 2]], [[4, 8]]], dates=dates)
    other = Components([[[2, 8]], [[8, 32]]], dates=dates)
    point = Components([4, 2], dates=dates)
    np.testing.assert_array_equal(
        (other / draws).to_array(), [[[2, 4]], [[2, 4]]]
    )
    with pytest.raises(ValueError, match="sample"):
        _ = point - draws
    with pytest.raises(ValueError, match="sample"):
        component_math(
            draws,
            "+",
            Components(np.ones((2, 1, 3)), dates=dates),
            broadcast=True,
        )
    discounted = component_math(draws, "-", point, broadcast=True)
    np.testing.assert_array_equal(discounted.to_array(), [[[-3, -2]], [[2, 6]]])
    gap = component_math(point, "-", draws, broadcast=True)
    np.testing.assert_array_equal(gap.to_array(), -discounted.to_array())


def test_metadata_conflicts():
    """Never silently drop dates, components or static fields."""
    left = _series(np.ones(5))
    with pytest.raises(ValueError, match="dates"):
        _ = left + Components(np.ones(5), dates=_DATES + pd.Timedelta(1, "ns"))
    with pytest.raises(ValueError, match="labels"):
        _ = left + _series(np.ones(5), components=["other"])
    static = pd.DataFrame({"city": ["NY"]}, index=["series"])
    right = _series(np.ones(5), static=static)
    with pytest.raises(ValueError, match="static"):
        _ = left + right
    with pytest.raises(ValueError, match="static"):
        _ = _series(np.ones(5), static=static.assign(city="LA")) + right


@pytest.mark.parametrize(
    "bad",
    [True, "2", 2**53 + 1, np.nan, np.inf, 2j, np.array([4]), np.ones(5)],
)
def test_reject_bad_constant(bad):
    """Unlabeled arrays and inexact constants cannot bypass the label checks."""
    left = _series(np.ones(5))
    with pytest.raises(ValueError):
        _ = left + bad
    with pytest.raises(ValueError):
        _ = bad + left


def test_invalid_operations():
    """Avoid nonfinite outputs, invalid flags and unsupported operators."""
    left = _series([0, 1, 2, 3, 4])
    with pytest.raises(ValueError, match="zero"):
        _ = left / 0
    with pytest.raises(ValueError, match="zero"):
        _ = 3 / left
    with pytest.raises(ValueError, match="nonfinite"):
        _ = left * 1e308
    with pytest.raises(ValueError, match="Expected"):
        component_math(left, "**", 3)
    with pytest.raises(ValueError, match="boolean"):
        component_math(left, "*", 1, broadcast=1)
    with pytest.raises(ValueError, match="Components"):
        component_math(1, "-", 3)


def test_operators_of_one_series_match_numpy():
    """Every label and publication time survives a change of values."""
    values = np.array([[-1.25, 2.5], [0.0, -3.75], [4.0, 1.0]])
    series = Components(
        values,
        dates=_DATES[:3],
        components=["b", "a"],
        available_at=np.column_stack([_DATES[:3], _DATES[1:4]]),
        static=pd.DataFrame({"zone": [1, 2]}, index=["b", "a"]),
    )
    for changed, expected in (
        (-series, -values),
        (abs(series), np.abs(values)),
        (series**2, values**2),
        (abs(series) ** 0.5, np.abs(values) ** 0.5),
        (round(series), np.round(values)),
        (round(series, 1), np.round(values, 1)),
    ):
        np.testing.assert_allclose(changed.to_array()[:, :, 0], expected)
        assert changed.with_values(series.to_array()) == series
    np.testing.assert_array_equal(series.to_array()[:, :, 0], values)
    for exponent in (0.5, -1, 1e6):
        with pytest.raises(ValueError, match="zero or nonfinite"):
            _ = series**exponent
    with pytest.raises(ValueError, match="scalar"):
        _ = series**np.nan
    with pytest.raises(TypeError):
        _ = series**series


def test_equality_covers_values_labels_releases_and_attributes():
    """One differing part is enough to make two series unequal."""
    static = pd.DataFrame({"city": ["NY"]}, index=["series"])
    series = _series([1, 2, 3, 4, 5], available_at=_DATES, static=static)
    assert series == series.select()
    assert hash(series) == hash(series.select())
    late = _DATES + pd.Timedelta(1, "h")
    for other in (
        series + 1,
        series.select(end=_DATES[3]),
        series.shift(1),
        _series([1, 2, 3, 4, 5], components=["x"]),
        _series([1, 2, 3, 4, 5], available_at=late, static=static),
        _series([1, 2, 3, 4, 5], static=static),
        _series([1, 2, 3, 4, 5], available_at=_DATES),
        _series([1] * 5, available_at=_DATES, static=static.assign(city="LA")),
        5,
        None,
    ):
        assert series != other
