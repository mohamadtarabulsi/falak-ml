# SPDX-License-Identifier: SUL-1.0
"""Automatic mode for tables whose dates follow no usual calendar."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _auto_plan

_DAY = pd.Timedelta(1, "D")


def _read(table):
    """Returns the plan and the rows after all repairs, without training."""
    plan = _auto_plan.Plan()
    return plan, _auto_plan.rows(plan, table)[0].data


def _values(dates):
    noise = np.random.default_rng(0).normal(size=len(dates))
    return pd.DataFrame({"Date": dates, "Sales": 100 + noise.round(2)})


@pytest.mark.parametrize("move", ["15th", "last weekday"])
def test_monthly_dates_move_to_the_first_and_gaps_stay(move):
    table = _values(pd.date_range("2022-01-01", periods=40, freq="MS"))
    table = table.drop([20, 31])
    dates = {
        "15th": table["Date"] + pd.Timedelta(14, "D"),
        "last weekday": table["Date"] + pd.offsets.BMonthEnd(0),
    }[move]
    plan, rows = _read(table.assign(Date=dates))
    pd.testing.assert_frame_equal(rows, _read(table)[1])
    assert plan.values["empty"] is None
    assert plan.reasons["combine"] == (
        "nearly every month has one row, and its date moves to the first day "
        "of the month"
    )


@pytest.mark.parametrize("days", [-1, 1])
def test_one_odd_date_does_not_turn_a_missing_week_into_zero(days):
    mondays = pd.date_range("2024-01-01", periods=60, freq="7D")
    table = _values(mondays)
    odd = table["Date"].mask(table.index == 30, mondays[30] + days * _DAY)
    plan, rows = _read(table.assign(Date=odd).drop([40, 41]))
    assert plan.values["empty"] is None
    assert plan.reasons["combine"].endswith("the last day of the week")
    weeks = rows.set_index("ds")["y"].dropna()
    assert weeks.between(90, 110).all()
    kept = weeks.reindex(mondays + 6 * _DAY).to_numpy()
    wrong = [40, 41] if days == 1 else [29, 30, 40, 41]
    expected = np.delete(table["Sales"].to_numpy(), wrong)
    np.testing.assert_allclose(np.delete(kept, wrong), expected)


def test_a_list_of_sales_still_adds_up_and_fills_empty_weeks():
    mondays = pd.date_range("2024-01-01", periods=40, freq="7D")
    dates = mondays.append([mondays[:12] + 2 * _DAY, mondays[:3] + 4 * _DAY])
    table = _values(dates).assign(Sales=5.0)
    plan, rows = _read(table[table["Date"] != mondays[20]])
    assert (plan.values["combine"], plan.values["empty"]) == ("sum", 0)
    assert rows["y"].tolist() == [15] * 3 + [10] * 9 + [5] * 8 + [0] + [5] * 19
