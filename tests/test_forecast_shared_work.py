# SPDX-License-Identifier: SUL-1.0
"""Work that several series share gives the same answers as separate work."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _alike
from falak_ml.forecast import _pooled
from falak_ml.forecast import _predictor_local
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_features
from falak_ml.forecast import _shared


def _series(name, periods, late=None):
    dates = pd.date_range(end="2025-06-30", periods=periods, unit="ns")
    rng = np.random.default_rng(periods)
    frame = pd.DataFrame(
        {
            "unique_id": name,
            "ds": dates,
            "y": 9 + 3 * np.sin(np.arange(periods) / 7 * 2 * np.pi),
            "available_at": dates,
        }
    )
    frame["y"] += rng.normal(size=periods)
    if late is not None:
        frame.loc[late, "available_at"] += pd.Timedelta(3, "D")
    return frame


def _checked(frame, freq="D"):
    return _ragged.checked_history(frame, freq, (), (), (), ())[0]


@pytest.mark.parametrize("freq", ["D", "MS", "W-SUN"])
def test_next_dates_match_each_calendar(freq):
    """Series share a calendar only from the same first date onward."""
    parts = [
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": pd.date_range(start, periods=periods, freq=freq),
                "y": 1.0,
            }
        )
        for name, start, periods in (
            ("a", "2024-01-01", 5),
            ("b", "2024-01-01", 9),
            ("c", "2024-03-01", 7),
        )
    ]
    checked = _checked(pd.concat(parts, ignore_index=True), freq)
    for part in parts:
        rows = checked[checked["unique_id"] == part["unique_id"].iloc[0]]
        dates = pd.date_range(
            part["ds"].iloc[0], periods=len(part) + 1, freq=freq
        )
        assert list(rows["origin"]) == list(dates[1:])


def test_a_gap_is_reported_for_its_own_series():
    whole = _series("a", 30)
    broken = _series("b", 30).drop(index=11)
    with pytest.raises(ValueError, match="b.*2025-06-12"):
        _checked(pd.concat([whole, broken], ignore_index=True))


@pytest.mark.parametrize(
    "recipe",
    [
        forecast.model("seasonal", period=7),
        forecast.model("ets", period=7),
        forecast.model("croston"),
        forecast.select_four_theta(period=7),
    ],
    ids=["seasonal", "ets", "croston", "four_theta"],
)
def test_series_forecast_together_match_separate_calls(recipe):
    """A late value in one series must not change what the others can use."""
    history = pd.concat(
        [
            _series("a", 70),
            _series("b", 57),
            _series("c", 70, late=60),
            _series("d", 70),
            _series("e", 57),
        ],
        ignore_index=True,
    )
    calls = []

    def member(rows):
        rows = rows.reset_index(drop=True)
        return _predictor_local.LocalMember(recipe, rows, 5, "D")

    together = member(history).predict()
    separate = pd.concat(
        [member(rows).predict() for _, rows in history.groupby("unique_id")],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(together, separate)

    def count(rows, future, *, freq):
        calls.append(list(rows["unique_id"].unique()))
        return recipe(rows, future, freq=freq)

    single = member(history)
    object.__setattr__(single, "recipe", count)
    # pylint: disable-next=protected-access
    single._forecast_alike(single.make_future_dataframe())
    assert sorted(calls) == [["a", "d"], ["b", "e"], ["c"]]


def test_series_in_one_call_need_the_same_requests():
    frame = pd.concat([_series(name, 9) for name in "abcd"], ignore_index=True)
    frame["origin"] = frame["ds"].max() + pd.Timedelta(1, "D")
    last = frame["origin"].iloc[0]
    earlier = last - pd.Timedelta(2, "D")
    requests = pd.DataFrame(
        [("a", last), ("b", earlier), ("b", last), ("c", last), ("d", last)],
        columns=["unique_id", "origin"],
    )
    assert _alike.groups(frame, requests) == [["a", "c", "d"], ["b"]]
    assert _alike.groups(frame, requests, 2) == [["a", "c"], ["d"], ["b"]]


def test_rows_of_named_series():
    frame = pd.DataFrame({"unique_id": list("aabccc"), "y": range(6)})
    rows = _alike.Rows(frame)
    assert list(rows.of(["c", "a"])["y"]) == [3, 4, 5, 0, 1]


def test_times_read_like_a_tuple():
    dates = pd.Series(pd.date_range("2025-01-01", periods=4))
    times = _shared.times(dates)
    dates.iloc[0] = pd.Timestamp("1999-01-01")
    expected = tuple(pd.date_range("2025-01-01", periods=4))
    assert times == expected and tuple(times) == expected
    assert times[1] == expected[1] and times[1:3] == expected[1:3]
    assert times != expected[:3] and times != _shared.times(dates)
    assert max(times) == expected[-1] and expected[2] in times
    assert repr(times) == "<4 timestamps>"
    assert copy.copy(times) is times and copy.deepcopy(times) is times
    assert pickle.loads(pickle.dumps(times)) == expected
    owned = np.array(times)
    owned[0] = owned[1]
    assert times == expected
    with pytest.raises(ValueError, match="read-only"):
        np.asarray(times)[0] = owned[1]


def test_times_keep_time_zones_and_objects():
    zoned = pd.Series(pd.date_range("2025-01-01", periods=2, tz="UTC"))
    assert isinstance(_shared.times(zoned), _shared.Shared)
    assert _shared.take(_shared.times(zoned), np.array([1]))[0] == zoned[1]
    plain = _shared.times(zoned.dt.tz_localize(None))
    assert _shared.take(plain, np.array([1, 0]))[0] == plain[1]


@pytest.mark.parametrize(
    ("lags", "shared"),
    [
        ((1,), True),
        ((3,), True),
        ((1, 2, 3, 4), True),
        ((2, 5, 8), True),
        ((4, 3, 2), True),
        ((1, 2, 7), False),
    ],
)
def test_lags_match_direct_shifts(lags, shared):
    """Evenly spaced lags point into the series instead of repeating it."""
    values = np.arange(60.0).reshape(2, 30) ** 1.5
    table = _regression_features.Features(lags, (), (), ()).history(values)
    first = max(lags)
    for column, lag in enumerate(lags):
        np.testing.assert_array_equal(
            table[:, :, column], values[:, first - lag : 31 - lag]
        )
    assert np.shares_memory(table, values) == shared


def test_only_tree_libraries_train_on_the_shared_table():
    """Ridge with copy_X=False centers its input, so it still gets a copy."""
    linear = pytest.importorskip("sklearn.linear_model")
    boosting = pytest.importorskip("lightgbm")
    seen = []

    def watched(kind):
        class Learner(kind):
            """Keeps the table it was trained on."""

            def fit(self, design, *args, **kwargs):
                seen.append(design)
                return super().fit(design, *args, **kwargs)

        Learner.__module__ = kind.__module__
        return Learner

    design = np.random.default_rng(0).normal(size=(50, 2))
    before = design.copy()
    batch = _pooled.Batch(design, design @ [1.0, 2.0], None)
    batch.fit(watched(linear.Ridge)(copy_X=False), preserve=True)
    batch.fit(watched(boosting.LGBMRegressor)(verbose=-1), preserve=True)
    assert not np.shares_memory(seen[0], design)
    assert np.shares_memory(seen[1], design)
    np.testing.assert_array_equal(design, before)


def test_released_rows_before_each_date():
    """Values published at the requested date itself do not count."""
    dates = pd.date_range("2025-01-01", periods=5)
    released = [dates[0], dates[1], dates[3], dates[3], dates[4]]
    frame = pd.DataFrame(
        {
            "unique_id": ["a"] * 5 + ["b"] * 5,
            "released_at": [*released, *dates],
        }
    )
    requests = pd.DataFrame(
        {
            "unique_id": ["b", "a", "a", "a"],
            "origin": [dates[4], dates[3], dates[4], dates[0]],
        }
    )
    # pylint: disable-next=protected-access
    counts = _predictor_presets._released(frame, requests)
    assert counts.tolist() == [4, 2, 4, 0]
