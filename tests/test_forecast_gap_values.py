# SPDX-License-Identifier: SUL-1.0
"""Checks which earlier value stands in for a missing one."""

import types

import numpy as np
import pandas as pd
from pandas import testing
import pytest

from falak_ml import forecast
from falak_ml.forecast import _short_gaps

_WEEK = np.array([100, 105, 110, 115, 140, 160, 70])


def _config(max_gap, freq="D", past=()):
    return types.SimpleNamespace(
        freq=freq, max_gap=max_gap, known=(), past=past, sample_weight=None
    )


def _days(values, key="a", start="2026-01-01"):
    dates = pd.date_range(start, periods=len(values))
    return pd.DataFrame({"unique_id": key, "ds": dates, "y": values})


def _by_hand(values, season):
    """Fills one series with a loop that follows the written rule."""
    filled, gain, last = values.copy(), 0.0, 0
    for place, value in enumerate(values):
        if np.isnan(value):
            back = place - season * -(-(place - last) // season)
            use = back if back >= 0 and gain > 0 else last
            filled[place] = values[last if np.isnan(values[use]) else use]
            continue
        if place >= season:
            misses = np.abs(value - values[[place - 1, place - season]])
            gain += 0.0 if np.isnan(misses).any() else misses[0] - misses[1]
        last = place
    return filled


@pytest.mark.parametrize("seed", range(6))
def test_fills_agree_with_a_loop(seed):
    rng = np.random.default_rng(seed)
    parts, expected = [], []
    for name in "abcd":
        size = rng.integers(4, 90)
        weekly = _WEEK[np.arange(size) % 7] * rng.integers(0, 2)
        values = weekly + rng.normal(0, 20, size).cumsum() / 3
        values[1:][rng.random(size - 1) < 0.25] = np.nan
        # All series end together, so that the last gap has a common end.
        start = pd.Timestamp("2026-05-01") - pd.Timedelta(size, "D")
        parts.append(_days(values, name, start))
        expected.append(_by_hand(values, 7))
    rows = pd.concat(parts, ignore_index=True)
    shown = rows["ds"].max() == rows["ds"]
    rows.loc[shown & rows["unique_id"].eq("a"), "y"] = 1.0
    expected[0][-1] = 1.0
    done = _short_gaps.complete(rows.dropna(subset="y"), _config(90))
    np.testing.assert_array_equal(done["y"], np.concatenate(expected))


def test_a_late_store_repeats_the_same_weekdays():
    noise = np.random.default_rng(0).normal(1, 0.02, (2, 126))
    # The last date is a Monday, and West ends on a Saturday.
    week = np.tile(np.roll(_WEEK, -1), 18)
    rows = pd.concat(
        [
            _days(week * noise[0], "east", "2026-01-06"),
            _days(week[:-2] * 2 * noise[1, :-2], "west", "2026-01-06"),
        ]
    )
    fitted = forecast.Predictor(7, max_gap=2).fit(rows, windows=3)
    west = rows[rows["unique_id"].eq("west")]["y"].to_numpy()
    np.testing.assert_array_equal(fitted.filled["y"], west[[-7, -6]])
    found = fitted.predict().query("unique_id == 'west'")["prediction"]
    np.testing.assert_allclose(found, 2 * week[:7], rtol=0.05)


def test_a_series_without_a_weekly_pattern_repeats_its_last_value():
    steps = np.repeat([10.0, 50, 20, 80, 30], 12)
    steps[[30, 31, 59]] = np.nan
    steps = np.append(steps, 7.0)
    done = _short_gaps.complete(_days(steps).dropna(), _config(2))
    assert done["y"][[30, 31, 59]].tolist() == [20, 20, 30]


def test_a_closed_weekday_is_never_filled_with_another_opening():
    # From Monday on, with a Sunday that never opens.
    sales = np.tile(np.where(_WEEK == 70, np.nan, _WEEK), 8)
    sales[[47, 49]] = np.nan  # A Saturday and the Monday after it.
    rows = _days(sales, start="2026-01-05").dropna()
    done = _short_gaps.complete(rows, _config(3))["y"].to_numpy()
    assert done[47] == 160 and done[49] == 100
    # The Sunday between them repeats Friday, the last day that was open.
    assert done[48] == 140
    assert (np.delete(done[6::7], 6) == 160).all()


def test_a_fill_never_looks_ahead():
    rng = np.random.default_rng(3)
    values = _WEEK[np.arange(70) % 7] * rng.normal(1, 0.3, 70)
    values[rng.random(70) < 0.2] = np.nan
    values[[0, 40]] = 100.0
    rows = _days(values).dropna()
    whole = _short_gaps.complete(rows, _config(9))
    part = _short_gaps.complete(rows[rows["ds"] <= rows["ds"][40]], _config(9))
    testing.assert_frame_equal(whole[:41], part)


def test_a_fill_waits_for_both_values_that_decide_it():
    rows = _days(np.tile(_WEEK, 5)[:-1].astype(float)).drop(index=30)
    rows["available_at"] = rows["ds"] + pd.Timedelta(1, "D")
    rows["price"] = rows["y"] / 10
    config = _config(1, past=("price",))
    done = _short_gaps.complete(rows, config).loc[30]
    assert done["y"] == _WEEK[30 % 7] and done["price"] == done["y"] / 10
    assert done["available_at"] == pd.Timestamp("2026-02-01") - pd.Timedelta(
        1, "ns"
    )
    for place in (23, 29):  # A week before, and the day before.
        late = rows.copy()
        late.loc[place, "available_at"] = pd.Timestamp("2026-02-05")
        found = _short_gaps.complete(late, config)["available_at"][30]
        assert found == pd.Timestamp("2026-02-05")
