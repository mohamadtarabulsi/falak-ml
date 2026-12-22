# SPDX-License-Identifier: SUL-1.0
"""Automatic forecasts of shops that close and of tables with missing days."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import advanced, auto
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


def _two(days=119):
    """Two shops of different size, open every day."""
    return pd.concat([_sales(days), _sales(days, "Harbor", 300)])


@pytest.mark.parametrize("missing", ["2026-05-02", "2026-05-06"])
def test_saved_settings_survive_a_missing_day_and_a_late_shop(missing):
    first = _run(_two())
    data = _two(126)
    center = data["Store"].eq("Center")
    data = data[~(center & data["Date"].eq(missing))]
    again = advanced(data, first.settings)
    counts = again.forecast.groupby("Store").size()
    assert counts.to_dict() == {"Center": 7, "Harbor": 7}
    assert again.forecast["Date"].min() == pd.Timestamp("2026-05-07")
    assert not again.notes
    level = again.forecast.groupby("Store")["forecast"].min()
    np.testing.assert_allclose(level, [100, 300], rtol=0.03)


def test_a_table_without_gaps_is_forecast_as_before():
    first = _run(_two())
    strict = advanced(_two(), first.settings, max_gap=0)
    pd.testing.assert_frame_equal(first.forecast, strict.forecast)


def test_your_own_limit_for_gaps_decides_which_rows_count():
    data = _sales()
    paused = data["Date"].between("2026-03-01", "2026-03-04")
    result = _run(data[~paused], max_gap=2)
    assert result.settings.max_gap == 2
    assert any("starts on 2026-03-05" in note for note in result.notes)
    whole = _run(data[~paused])
    assert not any("starts on" in note for note in whole.notes)
    long = data["Date"].between("2026-03-01", "2026-03-12")
    filled = _run(data[~long], cut_gaps=False)
    assert filled.settings.max_gap == 12
    assert not any("starts on" in note for note in filled.notes)
