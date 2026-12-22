# SPDX-License-Identifier: SUL-1.0
"""A week must hold the seven days that its name says."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import past_forecasts

check_forecasts = past_forecasts.check_forecasts


def _sales():
    dates = pd.date_range("2024-12-01", "2025-08-31")
    random = np.random.default_rng(3)
    week = np.array([5, 6, 7, 9, 14, 20, 11])[dates.dayofweek]
    return pd.DataFrame(
        {"Date": dates, "Sales": 10 * week + random.integers(0, 9, len(dates))}
    )


@pytest.mark.parametrize(
    "name, weekday, side",
    [
        ("Week starting", 6, "first"),
        ("Week commencing", 5, "first"),
        ("week_start", 4, "first"),
        ("Week of", 6, "first"),
        ("Week ending", 3, "last"),
        ("WeekEnd", 0, "last"),
        # Without a word, late weekdays end a week and early ones start it.
        ("Week", 6, "last"),
        ("Week", 0, "first"),
    ],
)
def test_the_name_of_a_column_says_where_a_week_begins(name, weekday, side):
    sales = _sales()
    plan = []
    for date in sales["Date"][60:200]:
        if date.dayofweek == weekday:
            begin = date if side == "first" else date - pd.Timedelta(6, "D")
            end = begin + pd.Timedelta(6, "D")
            span = sales[sales["Date"].between(begin, end)]
            plan.append({name: date, "Forecast": span["Sales"].sum()})
    result = check_forecasts(pd.DataFrame(plan), sales, combine="sum")
    assert result.rows["error"].eq(0).all() and len(result.rows) == 20
    named = f"{plan[-1][name]:%Y-%m-%d} runs from "
    assert f"The week {named}{begin:%Y-%m-%d} to {end:%Y-%m-%d}" in str(result)


def test_a_week_that_starts_on_sunday_is_not_over_on_monday():
    dates = pd.date_range("2025-01-05", periods=30, freq="W-SUN")
    random = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "Week starting": dates,
            "Forecast": 100 + random.normal(0, 5, 30),
            "Actual": 100 + random.normal(0, 5, 30),
            "Made": dates + pd.Timedelta(1, "D"),
        }
    )
    result = check_forecasts(table)
    # On Monday, the last week that is over began eight days before.
    assert len(result.rows) == 30 and result.rows["ahead"].eq(1).all()
    ending = table.rename(columns={"Week starting": "Week ending"})
    with pytest.raises(ValueError, match="none of them is a forecast"):
        check_forecasts(ending)
