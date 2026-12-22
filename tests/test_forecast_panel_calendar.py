# SPDX-License-Identifier: SUL-1.0
"""Next dates of unequal histories against one pandas range per series."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _neural_future
from falak_ml.forecast import _ragged

_FIRST = {"MS": "2001-01-01", "W-SUN": "2001-01-07"}


def _panel(freq, seed, count=6, longest=40):
    """Draws series with different first and last dates on one calendar."""
    rng = np.random.default_rng(seed)
    first = _FIRST.get(freq, "2001-01-01")
    calendar = pd.date_range(first, periods=longest, freq=freq)
    parts = []
    for index in range(count):
        start, stop = np.sort(rng.choice(longest + 1, 2, replace=False))
        dates = calendar[start:stop]
        parts.append(pd.DataFrame({"unique_id": f"s{index}", "ds": dates}))
    return pd.concat(parts, ignore_index=True).assign(y=1.0)


def _next(data, freq):
    frame, _ = _ragged.checked_history(data, freq, (), (), (), ())
    return frame["origin"]


def _reference(data, freq):
    """Extends every series by one date on its own."""
    parts = []
    for _, dates in data.groupby("unique_id")["ds"]:
        whole = pd.date_range(dates.iloc[0], periods=len(dates) + 1, freq=freq)
        parts.append(whole[1:])
    return np.concatenate(parts)


@pytest.mark.parametrize("freq", ["h", "30min", "D", "2D", "B", "W-SUN", "MS"])
@pytest.mark.parametrize("seed", range(4))
def test_origins_and_future_dates(freq, seed):
    """Both tables equal those built series by series."""
    data = _panel(freq, seed)
    origins = _next(data, freq)
    np.testing.assert_array_equal(origins, _reference(data, freq))
    ends = origins.groupby(data["unique_id"]).max()
    origin = ends.max()
    result = _neural_future.dates(ends, 3, freq, origin)
    last = pd.date_range(origin, periods=3, freq=freq)[-1]
    expected = pd.concat(
        [
            pd.DataFrame(
                {"unique_id": key, "ds": pd.date_range(end, last, freq=freq)}
            )
            for key, end in ends.items()
        ],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(result, expected)


def test_one_calendar_serves_every_series(monkeypatch):
    """The number of calendars does not grow with the number of series."""
    built = []
    original = _ragged._calendar  # pylint: disable=protected-access

    def record(*args):
        built.append(args)
        return original(*args)

    monkeypatch.setattr(_ragged, "_calendar", record)
    monkeypatch.setattr(_neural_future, "_calendar", record)
    data = _panel("W-SUN", 0, count=50)
    ends = _next(data, "W-SUN").groupby(data["unique_id"]).max()
    _neural_future.dates(ends, 3, "W-SUN", ends.max())
    assert len(built) == 2


def test_series_that_share_no_calendar():
    """Separate years and different weekdays are checked one by one."""
    old = pd.DataFrame({"ds": pd.date_range("2001-01-01", periods=9)})
    new = pd.DataFrame({"ds": pd.date_range("2003-01-01", periods=9)})
    data = pd.concat([old.assign(unique_id="a"), new.assign(unique_id="b")])
    origins = _next(data.assign(y=1.0), "D")
    np.testing.assert_array_equal(origins, data["ds"] + pd.Timedelta(1, "D"))
    weekly = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": pd.date_range(day, periods=5, freq="7D"),
                }
            )
            for key, day in (
                ("a", "2001-01-01"),
                ("b", "2001-01-03"),
                ("c", "2001-01-15"),
            )
        ]
    )
    origins = _next(weekly.assign(y=1.0), "7D")
    np.testing.assert_array_equal(origins, weekly["ds"] + pd.Timedelta(7, "D"))
    # Neither the first nor the last series reveals the one in between.
    ends = origins.groupby(weekly["unique_id"].to_numpy()).max()
    with pytest.raises(ValueError, match="aligned dates"):
        _neural_future.dates(ends, 3, "7D", ends.max())


@pytest.mark.parametrize("freq", ["D", "W-SUN", "MS"])
def test_a_missing_or_shifted_row_is_still_found(freq):
    """A date that another series has does not hide the gap."""
    data = _panel(freq, 1)
    full = data["unique_id"].value_counts().idxmax()
    rows = data.index[data["unique_id"] == full]
    gap = data.loc[rows[1], "ds"]
    other = data[data["unique_id"] == full].assign(unique_id="z")
    for table in (data, pd.concat([data, other], ignore_index=True)):
        with pytest.raises(ValueError, match=f"for {full}. No row for {gap}"):
            _next(table.drop(index=rows[1]), freq)
    moved = data.copy()
    moved.loc[rows[-1], "ds"] += pd.Timedelta(1, "s")
    with pytest.raises(ValueError, match=f"for {full}"):
        _next(moved, freq)
