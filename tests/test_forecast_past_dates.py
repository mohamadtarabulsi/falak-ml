# SPDX-License-Identifier: SUL-1.0
"""Tests the ways in which files write dates and numbers of the past."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import check_forecasts

_SWAP = "Day and month could be swapped"


def _days(periods=212, items="A") -> pd.DataFrame:
    """Lists the sales of every day from January to July."""
    dates = pd.date_range("2025-01-01", periods=periods)
    random = np.random.default_rng(3)
    parts = [
        pd.DataFrame({"Date": dates, "SKU": name}).assign(
            Sales=random.integers(1200, 1900, periods)
        )
        for name in items
    ]
    return pd.concat(parts, ignore_index=True)


def _months(style=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns perfect forecasts of a year and the outcomes of three."""
    dates = pd.date_range("2023-01-01", periods=36, freq="MS")
    real = pd.DataFrame({"Month": dates, "Sales": np.arange(36) ** 2})
    plan = real.tail(12).rename(columns={"Sales": "Forecast"})
    if style:
        plan["Month"] = plan["Month"].dt.strftime(style)
    return plan, real


def _plan(days: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    """Copies the sales of some days as their forecast."""
    rows = days[days["Date"].between(first, last)]
    return rows.rename(columns={"Sales": "Forecast"})


def _notes(check) -> str:
    return "\n".join(check.notes)


@pytest.mark.parametrize("name", ["Month", "Date"])
@pytest.mark.parametrize("other", ["%Y-%m-%d", None])
def test_other_table_settles_the_day_of_months(name, other):
    plan, real = _months("%d/%m/%Y")
    if other:
        real["Month"] = real["Month"].dt.strftime(other)
    check = check_forecasts(plan.rename(columns={"Month": name}), real)
    assert len(check.rows) == 12
    assert check.table.loc[0, "mae"] == 0
    assert f"Read 01/12/2025 in {name} as 2025-12-01, which fits" in _notes(
        check
    )


def test_first_week_of_a_month_is_not_seven_months():
    days = _days()
    plan = _plan(days, "2025-07-01", "2025-07-07")
    made = plan["Date"] - pd.Timedelta(3, "D")
    plan = plan.assign(
        Date=plan["Date"].dt.strftime("%d/%m/%Y"),
        Made=made.dt.strftime("%d/%m/%Y"),
    )
    # The day of the forecast above 12 settles all dates of the table.
    assert check_forecasts(plan, days).table.loc[0, "mae"] == 0
    check = check_forecasts(plan.drop(columns="Made"), days)
    assert check.table.loc[0, "mae"] == 0
    assert check.rows["ds"].max() == pd.Timestamp("2025-07-07")
    # The same holds for sales of a few days against dated forecasts.
    few = days[days["Date"].dt.month.eq(7) & days["Date"].dt.day.lt(8)]
    few = few.assign(Date=few["Date"].dt.strftime("%d/%m/%Y"))
    plan = _plan(days, "2025-07-01", "2025-07-07")
    assert check_forecasts(plan, few).table.loc[0, "mae"] == 0


def test_errors_mention_that_day_and_month_could_be_swapped():
    days = _days()
    plan, _ = _months("%d/%m/%Y")
    check = check_forecasts(plan.rename(columns={"Month": "Date"}), days)
    assert _SWAP in _notes(check)
    later = days.assign(Date=days["Date"] + pd.Timedelta(700, "D"))
    single = plan.head(1).rename(columns={"Month": "Date"})
    single["Date"] = "05/06/2025"
    with pytest.raises(ValueError, match=f"No forecast matches.*{_SWAP}"):
        check_forecasts(single, later, freq="D")


@pytest.mark.parametrize("kind", [int, str, float])
def test_months_as_six_digits(kind):
    plan, real = _months("%Y%m")
    plan["Month"] = plan["Month"].astype(int).astype(kind)
    for rows in (plan, plan.tail(2)):
        check = check_forecasts(rows, real)
        assert check.rows["ds"].max() == pd.Timestamp("2025-12-01")
        assert check.table.loc[0, "mae"] == 0
        assert "Read 202512 in Month as the month 2025-12" in _notes(check)


@pytest.mark.parametrize(
    ("name", "first"), [("Period", 202531), ("Week", 202501), ("KW", 31)]
)
def test_numbers_of_weeks_need_a_date(name, first):
    numbers = range(first, first + 8)
    log = pd.DataFrame({name: numbers, "Forecast": 5.0, "Actual": 4.0})
    message = f"{name} holds numbers of weeks, such as {first + 7}"
    with pytest.raises(ValueError, match=message):
        check_forecasts(log, date=name)


def test_points_between_thousands_beside_dates_with_points(tmp_path):
    days = _days(items="AB")
    plan = _plan(days, "2025-07-01", "2025-07-31")
    plan["Forecast"] += 50
    days["Date"] = days["Date"].dt.strftime("%d.%m.%Y")
    days["Sales"] = [f"{value:,}".replace(",", ".") for value in days["Sales"]]
    days.to_csv(tmp_path / "ist.csv", sep=";", index=False)
    check = check_forecasts(plan, tmp_path / "ist.csv")
    assert check.table.loc[0, "mae"] == 50
    entry = days["Sales"].iloc[-1]
    whole = entry.replace(".", "")
    assert f"Read {entry} in Sales as {whole}" in _notes(check)
    # Kilograms can have three digits after the point too.
    days["Sales"] = days["Sales"].where(days.index != 5, "1.25")
    days.to_csv(tmp_path / "kg.csv", sep=";", index=False)
    check = check_forecasts(plan, tmp_path / "kg.csv")
    assert check.rows["actual"].max() < 2


@pytest.mark.parametrize("form", ["%m", "%b", "%B", None])
def test_year_and_month_in_two_columns(form):
    dates = pd.date_range("2023-01-01", periods=24, freq="MS")
    month = dates.month if form is None else dates.strftime(form)
    table = pd.DataFrame({"Year": dates.year, "Month": month})
    table = table.assign(Forecast=105.0, Actual=100.0 + np.arange(24))
    plan = table.drop(columns="Actual").iloc[::-1]
    for tables in ([table], [plan, table.drop(columns="Forecast")]):
        check = check_forecasts(*tables)
        rows = check.rows.sort_values("ds")
        assert rows["ds"].tolist() == dates.tolist()
        assert rows["actual"].tolist() == table["Actual"].tolist()
        assert "Read Year and Month together as the date" in check.notes


def test_parts_of_the_date_beside_the_date_or_in_three_columns():
    dates = pd.date_range("2024-01-01", periods=60)
    table = pd.DataFrame({"Day": dates.day, "Month": dates.month})
    table = table.assign(Year=dates.year, Forecast=5.0, Actual=4.0)
    for frame in (table, table.assign(Date=dates)):
        assert check_forecasts(frame).rows["ds"].tolist() == dates.tolist()
    quarters = table[:4].assign(Quarter=["Q1", "Q2", "Q3", "Q4"])
    check = check_forecasts(quarters.drop(columns=["Month", "Day"]))
    assert check.rows["ds"].dt.month.tolist() == [1, 4, 7, 10]
    table = table.astype({"Month": object})
    table.loc[3, "Month"] = "?"
    with pytest.raises(ValueError, match=r"hold 2024, \? and 4 in row 4"):
        check_forecasts(table)


def test_total_below_the_dates_is_left_out():
    dates = pd.date_range("2025-01-05", periods=30, freq="W-SUN")
    table = pd.DataFrame({"Week": dates.strftime("%Y-%m-%d")})
    table = table.assign(Forecast=52.0, Actual=50.0)
    table.loc[30] = ["Total", 1560.0, 1500.0]
    plan, real = table[["Week", "Forecast"]], table[["Week", "Actual"]]
    for tables in ([table], [plan, real]):
        check = check_forecasts(*tables)
        assert check.table.loc[0, ["forecasts", "mae"]].tolist() == [30, 2]
        note = "Left out 1 row with a total in place of a date"
        assert note in check.notes
