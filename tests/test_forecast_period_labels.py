# SPDX-License-Identifier: SUL-1.0
"""Which days a date stands for after rows are combined into periods."""

import pandas as pd
import pytest

from falak_ml import forecast


@pytest.mark.parametrize(
    ("freq", "words"),
    [
        ("W", ["Each date is the last day of its week, Monday to Sunday"]),
        (
            "W-FRI",
            ["Each date is the last day of its week, Saturday to Friday"],
        ),
        ("ME", ["Each date is the last day of its month"]),
        ("QE", ["Each date is the last day of its quarter"]),
        ("MS", []),
        ("D", []),
    ],
)
def test_a_date_that_ends_its_period_is_explained(freq, words):
    dates = pd.date_range("2024-01-01", "2025-12-31")
    rows = pd.DataFrame({"ds": dates, "y": 1.0})
    clean = forecast.clean_data(rows, freq=freq, combine="sum")
    assert [note for note in clean.notes if "Each date" in note] == words
    # The days up to the date, as far as the words say, add up to its value.
    if freq == "W-FRI":
        week = clean.data.iloc[5]
        assert week["ds"].day_name() == "Friday" and week["y"] == 7


def test_weekly_rows_that_are_added_up_need_no_word_on_their_date():
    dates = pd.date_range("2025-01-05", periods=30, freq="W-SUN").repeat(2)
    clean = forecast.clean_data(
        pd.DataFrame({"ds": dates, "y": 1.0}), combine="sum"
    )
    assert clean.notes == ("Combined 60 rows into 30 (W-SUN) by sum",)
