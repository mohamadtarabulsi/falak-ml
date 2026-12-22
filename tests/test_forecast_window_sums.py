# SPDX-License-Identifier: SUL-1.0
"""Rolling statistics from halves equal plain loops over each window."""

import math
import statistics

import numpy as np
import pytest

from falak_ml.forecast import _window_sums, lag_plan

_STATISTICS = {
    "sum": math.fsum,
    "mean": statistics.fmean,
    "std": statistics.stdev,
}


def _spec(statistic, width, period=1):
    """Describe a window that needs all its values."""
    return lag_plan.Window(statistic, period, width, width)


def _rolling(values, specs):
    """Aggregate the windows that end at each row of one series."""
    requests = [(spec, 0) for spec in specs]
    return _window_sums.rolling(values, np.zeros(len(values)), requests)


@pytest.mark.parametrize("rows", [7, 40, 2**14])
@pytest.mark.parametrize("statistic", _STATISTICS)
def test_equal_to_plain_loops(monkeypatch, statistic, rows):
    """Read windows of any length across the blocks of rows."""
    monkeypatch.setattr(_window_sums, "_ROWS", rows)
    values = np.random.default_rng(3).normal(5.0, 2.0, 150)
    specs = [
        _spec(statistic, width, period)
        for width in (2, 3, 7, 8, 28, 45, 149)
        for period in (1, 3, 7)
    ]
    for spec, actual in zip(specs, _rolling(values, specs)):
        span = (spec.width - 1) * spec.period
        assert np.isnan(actual[:span]).all()
        expected = [
            _STATISTICS[statistic](
                values[row - span : row + 1 : spec.period].tolist()
            )
            for row in range(span, len(values))
        ]
        np.testing.assert_allclose(actual[span:], expected, rtol=1e-13)


_REQUESTS = [
    (_spec(statistic, width, period), age)
    for statistic in _STATISTICS
    for width, period in ((2, 1), (7, 1), (3, 4))
    for age in (1, 5)
] + [(lag_plan.Window("sum", width=1, minimum=1), 4)]


@pytest.mark.parametrize("rows", [5, 16, 2**14])
def test_shifted_windows_stay_within_their_series(monkeypatch, rows):
    """Neither the age nor the width may reach into the series above."""
    monkeypatch.setattr(_window_sums, "_ROWS", rows)
    lengths = [1, 30, 3, 12, 1, 2, 40, 5]
    values = np.random.default_rng(6).normal(5.0, 2.0, sum(lengths))
    numbers = np.repeat(np.arange(len(lengths)), lengths)
    results = _window_sums.rolling(values, numbers, _REQUESTS)
    for (spec, age), actual in zip(_REQUESTS, results, strict=True):
        span = age + (spec.width - 1) * spec.period
        expected = []
        for number in range(len(lengths)):
            series = values[numbers == number]
            for row in range(len(series)):
                window = series[row - span : row - age + 1 : spec.period]
                expected.append(
                    _STATISTICS[spec.statistic](window.tolist())
                    if row >= span
                    else np.nan
                )
        np.testing.assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize("rows", [18, 47, 2**14])
@pytest.mark.parametrize("lengths", [[1, 30, 3, 40, 16, 4], [17, 1], [3, 2]])
def test_complete_rows_are_those_of_all_rows(monkeypatch, lengths, rows):
    """Skipping incomplete rows changes no bit of the others."""
    monkeypatch.setattr(_window_sums, "_ROWS", rows)
    values = np.random.default_rng(7).normal(5.0, 2.0, sum(lengths))
    starts = np.cumsum([0, *lengths[:-1]])
    matrix, chosen, following = _window_sums.complete(
        values, starts, _REQUESTS, 2
    )
    # One empty row after each series makes room for the following one.
    longer = np.array(lengths) + 1
    numbers = np.repeat(np.arange(len(lengths)), longer)
    slots = longer.cumsum() - 1
    padded = np.full(len(numbers), np.nan)
    inside = ~np.isin(np.arange(len(numbers)), slots)
    padded[inside] = values
    expected = np.array(_window_sums.rolling(padded, numbers, _REQUESTS))
    np.testing.assert_array_equal(following, expected[:, slots])
    expected = expected[:, inside]
    known = ~np.isnan(expected).any(axis=0)
    np.testing.assert_array_equal(chosen, np.flatnonzero(known))
    np.testing.assert_array_equal(matrix[:-2], expected[:, known])
    assert matrix.shape == (len(_REQUESTS) + 2, known.sum())


@pytest.mark.parametrize("statistic", _STATISTICS)
@pytest.mark.parametrize("width", [2, 5, 7, 28, 45])
def test_the_last_window_has_the_same_bits(statistic, width):
    """Training rows and recursive steps agree in every bit."""
    values = np.random.default_rng(4).normal(size=(60, 3)) * 1e3
    spec = _spec(statistic, width)
    rolling = [_rolling(x, [spec])[0] for x in values.T]
    actual = [_window_sums.last(values[:end], spec) for end in range(45, 61)]
    np.testing.assert_array_equal(
        np.transpose(actual), np.array(rolling)[:, 44:]
    )


@pytest.mark.parametrize("statistic", _STATISTICS)
def test_values_outside_a_window_leave_no_trace(statistic):
    """A huge value changes only the windows that contain it."""
    values = np.random.default_rng(5).normal(size=80)
    specs = [_spec(statistic, 7), _spec(statistic, 5, 3)]
    changed = values.copy()
    changed[40] = 1e200
    for spec, before, after in zip(
        specs,
        _rolling(values, specs),
        _rolling(changed, specs),
    ):
        inside = np.isin(
            np.arange(80), 40 + spec.period * np.arange(spec.width)
        )
        np.testing.assert_array_equal(before[~inside], after[~inside])
        assert (before[inside] != after[inside]).all()


def test_constant_windows_do_not_vary():
    """The deviation of equal values is zero, also after other values."""
    values = np.r_[np.arange(9.0) * 1e8, np.full(60, 0.1)]
    specs = [_spec("std", width) for width in (3, 7, 28, 45)]
    for spec, actual in zip(specs, _rolling(values, specs)):
        assert not actual[8 + spec.width :].any()


def test_missing_values_reach_only_their_windows():
    """A missing value makes each window that contains it missing."""
    values = np.arange(20.0)
    values[9] = np.nan
    specs = [_spec(statistic, 4) for statistic in _STATISTICS]
    for actual in _rolling(values, specs):
        missing = np.flatnonzero(np.isnan(actual)).tolist()
        assert missing == [0, 1, 2, 9, 10, 11, 12]


def test_shared_parts_are_joined_once(monkeypatch):
    """The mean and deviation of 7 and 28 days need six joins each."""
    joins = {"_add": 0, "_merge": 0}
    for name in joins:
        original = getattr(_window_sums, name)

        def join(*args, name=name, original=original):
            joins[name] += 1
            return original(*args)

        monkeypatch.setattr(_window_sums, name, join)
    specs = [
        _spec(statistic, width)
        for statistic in ("mean", "std", "sum")
        for width in (7, 28)
    ]
    _rolling(np.arange(100.0), specs)
    assert joins == {"_add": 6, "_merge": 6}
