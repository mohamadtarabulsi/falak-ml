# SPDX-License-Identifier: SUL-1.0
"""Daily outcomes must meet weekly and monthly forecasts as one value."""

import argparse

import numpy as np
import pandas as pd
import pytest

from falak_ml._commands import check_forecasts as command
from falak_ml.forecast import past_forecasts

check_forecasts = past_forecasts.check_forecasts


def _sales(end="2025-08-31", closed=()):
    """Daily sales of two shops that can close on some weekdays."""
    dates = pd.date_range("2025-01-01", end)
    dates = dates[~dates.day_of_week.isin(closed)]
    random = np.random.default_rng(1)
    parts = [
        pd.DataFrame(
            {
                "Date": dates,
                "Store": store,
                "Sold": size + random.integers(0, 30, len(dates)),
            }
        )
        for store, size in (("north", 50), ("south", 200))
    ]
    return pd.concat(parts, ignore_index=True)


def _plan(dates, name="Week", value=1000.0):
    parts = [
        pd.DataFrame({name: dates, "Store": store, "Forecast": value})
        for store in ("north", "south")
    ]
    return pd.concat(parts, ignore_index=True)


def _slow_sum(sales, first, last):
    """Adds up the days between two dates with a plain loop."""
    total = {}
    for row in sales.itertuples():
        if first <= row.Date <= last:
            total[row.Store] = total.get(row.Store, 0) + row.Sold
    return total


@pytest.mark.parametrize(
    "dates, name, first",
    [
        (pd.date_range("2025-07-07", periods=6, freq="W-MON"), "Week", 0),
        (pd.date_range("2025-07-13", periods=6, freq="W-SUN"), "Week end", -6),
    ],
)
def test_days_are_added_up_to_the_weeks_of_the_forecast(dates, name, first):
    sales = _sales()
    result = check_forecasts(_plan(dates, name), sales, combine="sum")
    assert len(result.rows) == 12
    for row in result.rows.itertuples():
        begin = row.ds + pd.Timedelta(first, "D")
        week = _slow_sum(sales, begin, begin + pd.Timedelta(6, "D"))
        assert row.actual == week[row.item]
    assert "one per week, by sum" in result.report()


def test_a_period_that_is_not_over_has_no_outcome():
    months = pd.date_range("2025-05-01", periods=4, freq="MS")
    plan = _plan(months, "Month")
    result = check_forecasts(plan, _sales("2025-08-20"), combine="sum")
    assert result.rows["ds"].max() == pd.Timestamp("2025-07-01")
    assert "actuals of a month that they cover only in part" in result.report()
    result = check_forecasts(plan, _sales("2025-08-31"), combine="sum")
    assert result.rows["ds"].max() == pd.Timestamp("2025-08-01")


def test_closed_days_do_not_make_a_week_incomplete():
    weeks = pd.date_range("2025-07-07", periods=8, freq="W-MON")
    # The last Saturday is August 30, and Sunday is always closed.
    sales = _sales(closed=(6,))
    result = check_forecasts(_plan(weeks), sales, combine="sum")
    assert result.rows["ds"].max() == weeks[-1]
    short = sales[sales["Date"] < "2025-08-29"]
    result = check_forecasts(_plan(weeks), short, combine="sum")
    assert result.rows["ds"].max() == weeks[-2]


def test_several_outcomes_of_one_day_are_combined():
    sales = _sales("2025-03-31")
    plan = _plan(pd.date_range("2025-03-01", periods=20), "Date", 60.0)
    twice = pd.concat([sales.assign(Till=till) for till in (1, 2)])
    with pytest.raises(ValueError, match='Pass combine="sum"'):
        check_forecasts(plan, twice.assign(Sold=np.arange(len(twice))))
    once = check_forecasts(plan, sales).rows["actual"]
    both = check_forecasts(plan, twice, combine="sum").rows["actual"]
    assert (both == 2 * once).all()
    mean = check_forecasts(plan, twice, combine="mean").rows["actual"]
    assert (mean == once).all()


def test_weeks_against_days_need_a_choice():
    weeks = _plan(pd.date_range("2025-07-07", periods=6, freq="W-MON"))
    message = 'one row per week and the actuals one per day.*combine="sum"'
    with pytest.raises(ValueError, match=message):
        check_forecasts(weeks, _sales())
    single = check_forecasts(weeks, _sales(), freq="D")
    assert single.rows["actual"].max() < 230
    with pytest.raises(ValueError, match="combine accepts"):
        check_forecasts(weeks, _sales(), combine="add")
    with pytest.raises(ValueError, match="second table"):
        check_forecasts(weeks.assign(Actual=1.0), combine="sum")
    move = pd.to_timedelta(weeks["Week"].dt.day % 3, unit="D")
    odd = weeks.assign(Week=weeks["Week"] + move)
    with pytest.raises(ValueError, match="Pass freq.* follow no calendar"):
        check_forecasts(odd, _sales(), combine="sum")


def test_the_command_can_combine(tmp_path, capsys):
    weeks = _plan(pd.date_range("2025-07-07", periods=6, freq="W-MON"))
    weeks.to_csv(tmp_path / "plan.csv", index=False)
    _sales().to_csv(tmp_path / "sales.csv", index=False)
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    words = [str(tmp_path / "plan.csv"), str(tmp_path / "sales.csv")]
    command.execute(parser.parse_args([*words, "--combine", "sum"]))
    assert "one per week, by sum" in capsys.readouterr().out


def test_actuals_split_further_than_the_forecasts_are_added_up():
    sales = _sales().rename(columns={"Store": "Product"})
    # The same value twice is no duplicate if the products differ.
    sales = pd.concat([sales, sales.assign(Product="tea")[:243]])
    days = sales.groupby("Date")["Sold"].sum()["2025-08-01":]
    plan = pd.DataFrame({"Date": days.index, "Forecast": days.to_numpy() + 2})
    with pytest.raises(ValueError, match="split by Product, and the forecasts"):
        check_forecasts(plan, sales)
    result = check_forecasts(plan, sales, combine="sum")
    assert len(result.rows) == 31 and result.rows["error"].eq(2).all()
    both = sales.assign(Store="north")
    with pytest.raises(ValueError, match="split by Product, and the forecasts"):
        check_forecasts(plan.assign(Store="north"), both)
    alone = sales[sales["Product"] == "south"]
    result = check_forecasts(plan.assign(Forecast=7.0), alone)
    assert len(result.rows) == 31


def test_days_against_weekly_actuals_need_a_choice():
    days = _sales().rename(columns={"Sold": "Forecast"})
    weeks = _plan(pd.date_range("2025-02-02", periods=9, freq="W-SUN"))
    weeks = weeks.rename(columns={"Forecast": "Actual"})
    message = 'one row per day and the actuals one per week. Add up.*freq="D"'
    with pytest.raises(ValueError, match=message):
        check_forecasts(days, weeks)
    result = check_forecasts(days, weeks, freq="D")
    assert len(result.rows) == 18
