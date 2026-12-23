# SPDX-License-Identifier: SUL-1.0
"""Planted mistakes are found, and ordinary noise is left alone."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml import tables


def _shops(count: int = 8, days: int = 200) -> pd.DataFrame:
    """Makes sales that follow the week, with a size per shop."""
    rng, frames = np.random.default_rng(3), []
    dates = pd.date_range("2026-01-05", periods=days)
    for shop in range(count):
        usual = np.where(dates.day_of_week >= 5, 60, 30) * (1 + shop / 4)
        frames.append(
            pd.DataFrame(
                {"date": dates, "shop": f"shop {shop}", "sales": usual}
            )
        )
    data = pd.concat(frames, ignore_index=True)
    return data.assign(sales=rng.poisson(data["sales"]))


def test_planted_days_are_found():
    """A zero and a value three times too high stand out in every shop."""
    data = _shops()
    assert len(forecast.unusual_dates(data).table) <= 2
    planted = np.arange(40, len(data), 160)
    data.loc[planted[::2], "sales"] = 0
    data.loc[planted[1::2], "sales"] *= 3
    found = forecast.unusual_dates(data)
    wanted = set(zip(data.loc[planted, "shop"], data.loc[planted, "date"]))
    seen = set(zip(found.table["unique_id"], found.table["ds"]))
    assert wanted <= seen
    assert len(seen - wanted) <= 2
    assert found.checked == len(data)
    assert f"{len(seen)} of 1,600 values of sales" in found.report()


def test_busy_weekends_are_usual():
    """The same weekday is the yardstick, not the days next to it."""
    dates = pd.date_range("2026-01-05", periods=140)
    sales = np.where(dates.day_of_week >= 5, 1000.0, 10.0)
    sales += np.random.default_rng(0).normal(size=140)
    found = forecast.unusual_dates(pd.DataFrame({"date": dates, "y": sales}))
    assert found.table.empty
    assert "None of the 140 values" in found.report()


def test_short_series_are_refused():
    """Ten days have no usual day yet."""
    with pytest.raises(ValueError, match="Every series is too short"):
        forecast.unusual_dates(_shops(count=2, days=10))


def test_impossible_cells_come_first():
    """A far number and a rare name beat rare mixes of ordinary values."""
    rng = np.random.default_rng(1)
    data = pd.DataFrame(
        {
            "customer_id": [f"c{n}" for n in range(600)],
            "age": rng.integers(20, 70, 600),
            "region": rng.choice(["north", "south"], 600),
            "joined": pd.date_range("2020-01-01", periods=600),
        }
    )
    data["age"] = data["age"].astype(float)
    data.loc[7, "age"] = 430
    data.loc[9, "region"] = "nrth"
    data.loc[11:30, "age"] = np.nan  # Blank cells are nothing special.
    found = tables.unusual_rows(data)
    assert set(found.table["row"][:2]) == {8, 10}
    assert "row 8: age is 430" in found.report()
    assert "row 10: region is nrth" in found.report()
    assert len(found.table) == 10
    assert len(tables.unusual_rows(data, count=3).table) == 3


@pytest.mark.parametrize(
    "data, message",
    [
        (pd.DataFrame({"a": range(5)}), "At least 20 rows"),
        (pd.DataFrame({"a": ["same"] * 30}), "No column has values"),
    ],
)
def test_tables_without_an_answer_are_refused(data, message):
    """Too few rows, or nothing to compare."""
    with pytest.raises(ValueError, match=message):
        tables.unusual_rows(data)
