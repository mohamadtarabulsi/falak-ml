# SPDX-License-Identifier: SUL-1.0
"""Horizons in words, such as 1 month, and where they end."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _auto_horizon as horizons

_QUICK = {
    "preset": None,
    "models": ["seasonal"],
    "trust": "none",
    "windows": 1,
    "calibration_windows": 2,
}


@pytest.mark.parametrize(
    "horizon, freq, last, end",
    [
        ("1 month", "D", "2026-01-31", "2026-02-28"),
        ("1 month", "D", "2026-02-28", "2026-03-31"),
        ("1 month", "D", "2026-10-31", "2026-11-30"),
        ("1 month", "D", "2026-01-15", "2026-02-15"),
        ("1 month", "D", "2026-01-30", "2026-02-28"),
        ("2 months", "D", "2025-12-31", "2026-02-28"),
        ("1 quarter", "D", "2026-06-30", "2026-09-30"),
        ("1 year", "D", "2027-12-31", "2028-12-31"),
        ("1 month", "h", "2026-01-31 23:00", "2026-02-28 23:00"),
        # A shop that opens from 9 to 18.
        ("1 month", "h", "2026-02-28 18:00", "2026-03-31 18:00"),
        ("1 month", "h", "2026-01-14 09:00", "2026-02-14 09:00"),
        # The month ends with a weekend.
        ("1 month", "B", "2026-02-27", "2026-03-31"),
        ("1 month", "W-SUN", "2026-03-29", "2026-04-26"),
        ("3 months", "MS", "2026-01-01", "2026-04-01"),
        ("3 months", "ME", "2026-01-31", "2026-04-30"),
        ("2 quarters", "QS-JAN", "2026-01-01", "2026-07-01"),
        ("1 year", "QE-DEC", "2025-12-31", "2026-12-31"),
        ("2 years", "YS-JAN", "2026-01-01", "2028-01-01"),
        ("1 week", "D", "2026-01-31", "2026-02-07"),
        # A weekend does not shorten a stretch of weekdays.
        ("3 days", "B", "2026-01-30", "2026-02-04"),
        ("1 week", "B", "2026-01-30", "2026-02-06"),
    ],
)
def test_a_horizon_starts_after_the_last_date(horizon, freq, last, end):
    last = pd.Timestamp(last)
    periods = horizons.count(horizon, freq, last)
    dates = _auto_dates.following(last, freq, periods)
    assert dates[-1] == pd.Timestamp(end)
    assert horizons.count(horizon, freq) >= periods


@pytest.mark.parametrize("words", [30, "30", "30 rows", "30 periods", "30 Row"])
def test_a_number_of_rows(words):
    assert horizons.count(words, "W-SUN", pd.Timestamp("2026-01-04")) == 30
    assert horizons.count(words, 1, 12) == 30


@pytest.mark.parametrize("words", ["next month", "Q1", "2026-12-31", "30s", ""])
def test_a_horizon_in_other_words_names_the_last_date(words):
    message = "counts from the last date of the table, which is 2026-11-30"
    with pytest.raises(ValueError, match=message):
        horizons.count(words, "D", pd.Timestamp("2026-11-30"))


def _sales(end, days=160):
    """Daily sales that repeat every week."""
    dates = pd.date_range(end=end, periods=days)
    noise = np.random.default_rng(0).normal(size=days)
    sales = 100 + 10 * dates.day_of_week + noise
    return pd.DataFrame({"Date": dates, "Sales": sales})


def _run(data, **change):
    return forecast.auto(
        data,
        "1 month",
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
    )


def test_next_month_ends_with_the_month_also_when_repeated(tmp_path):
    result = _run(_sales("2025-12-31"))
    dates = result.forecast["Date"]
    assert list(dates) == list(pd.date_range("2026-01-01", "2026-01-31"))
    assert result.settings.horizon == "1 month"
    result.settings.save(tmp_path / "settings.json")
    again = forecast.advanced(_sales("2026-01-31"), tmp_path / "settings.json")
    dates = again.forecast["Date"]
    assert list(dates) == list(pd.date_range("2026-02-01", "2026-02-28"))
    truth = 100 + 10 * dates.dt.day_of_week
    np.testing.assert_allclose(again.forecast["forecast"], truth, atol=5)


def test_a_later_month_may_need_more_history():
    weeks = _sales("2026-03-29", 7 * 90)[6::7].reset_index(drop=True)
    settings = _run(weeks[:-9], windows=5, calibration_windows=8).settings
    # The next month has 5 Sundays, and this one had 4.
    later = weeks[-settings.min_history - 5 : -5]
    assert len(forecast.advanced(later, settings).forecast) == 5


def test_rows_ahead_do_not_move_the_end(monkeypatch):
    table = _sales("2026-02-10")
    table.loc[table["Date"] > "2026-01-31", "Sales"] = np.nan
    seen = []
    count = horizons.count
    monkeypatch.setattr(
        horizons, "count", lambda *given: seen.append(count(*given)) or seen[-1]
    )
    forecast.can_predict(table, "1 month", times=False)
    assert seen == [28]
