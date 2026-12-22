# SPDX-License-Identifier: SUL-1.0
"""Automatic forecasts of shops that close and of tables with missing days."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import auto
from falak_ml.forecast import _scaled_errors

# Two quick models keep these runs short.
_QUICK = {"preset": None, "models": ["seasonal", "ridge"], "trust": "none"}
_SUNDAY = 6


def _sales(days=119, store="Center", size=100):
    """Daily sales from a Thursday to a Wednesday, with a high Saturday."""
    dates = pd.date_range("2026-01-01", periods=days)
    noise = np.random.default_rng(size).normal(size=days)
    level = size * (1 + 0.4 * (dates.dayofweek == 5))
    return pd.DataFrame({"Date": dates, "Store": store, "Sales": level + noise})


def _without(data, *weekdays):
    """Leaves out the rows of some weekdays."""
    return data[~data["Date"].dt.dayofweek.isin(weekdays)]


def _run(data, horizon="1 week", **change):
    return auto(
        data,
        horizon,
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
    )


@pytest.mark.parametrize("weekday", range(7))
def test_a_step_without_any_real_value_still_gets_a_range(weekday):
    # Every past week starts on a Thursday, so one step never has a value.
    result = _run(_without(_sales(), weekday))
    table = result.forecast.set_index(result.forecast["Date"].dt.dayofweek)
    table = table.drop(index=weekday, errors="ignore")
    assert len(table) == 6
    truth = np.where(table.index == 5, 140, 100)
    assert np.abs(table["forecast"] - truth).max() < 3
    assert (table["high"] - table["low"]).between(1, 10).all()


def test_missing_steps_leave_the_ranges_of_other_steps_alone():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-01-05", periods=56)
    rows = pd.DataFrame(
        {
            "model": "m",
            "unique_id": "a",
            "ds": dates,
            "origin": np.repeat(dates[::7], 7),
            "horizon": np.tile(np.arange(1, 8), 8),
            "prediction": 0.0,
            "actual": rng.normal(size=56),
        }
    )
    history = pd.DataFrame(
        {"unique_id": "a", "ds": dates, "y": rng.normal(size=56)}
    )
    targets = rows[:7].assign(ds=dates[:7] + pd.Timedelta(days=56))
    requests = [(0.1, True), (0.9, False)]

    def offsets(steps, wanted):
        source = rows[rows["horizon"].isin(steps)].reset_index(drop=True)
        ahead = targets[targets["horizon"].isin(wanted)].reset_index(drop=True)
        return _scaled_errors.offsets(source, ahead, history, requests)[0]

    seen = [1, 2, 4, 6]
    expected = offsets(seen, seen)
    every = offsets(seen, range(1, 8))
    assert np.isfinite(every).all()
    np.testing.assert_allclose(every[np.array(seen) - 1], expected)
    # Steps 3, 5 and 7 have no past error, yet their ranges have a usual width.
    width = np.ptp(every, axis=1)
    assert (width < 2 * width[np.array(seen) - 1].max()).all()
    assert (width > 0.5 * width[np.array(seen) - 1].min()).all()
