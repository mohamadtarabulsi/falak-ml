# SPDX-License-Identifier: SUL-1.0
"""Saved settings that meet another table or another question."""

import dataclasses

import numpy as np
import pytest

from falak_ml.forecast import advanced, auto
from tests import assistant_work as work


@pytest.fixture(name="settings", scope="module")
def fixture_settings():
    """The settings of a forecast for a week, with a planned price."""
    data = work.sales(120).assign(Price=np.tile(np.arange(120) % 3, 2))
    result = auto(data, 7, target="Sales", pretrained=False, change=work.QUICK)
    return dataclasses.replace(result.settings, known=[], past=["Price"])


@pytest.mark.parametrize(
    ("names", "lost"),
    [
        ({"Date": "Day"}, ["'Date' (date)"]),
        ({"Store": "Shop"}, ["'Store' (series)"]),
        ({"Price": "Cost"}, ["'Price' (past)"]),
        (
            {"Date": "Day", "Sales": "Turnover"},
            ["'Date' (date)", "'Sales' (target)"],
        ),
    ],
)
def test_columns_with_new_names_are_named(settings, names, lost):
    data = work.sales(120).assign(Price=1.0).rename(columns=names)
    with pytest.raises(ValueError) as caught:
        advanced(data, settings, progress=False)
    text = str(caught.value)
    names = ", ".join(lost)
    assert text.startswith(f"The table has no column {names}. ")
    assert str(list(data)) in text


def test_a_change_can_be_written_as_people_say_it():
    data = work.sales(120)
    change = {**work.QUICK, "horizon": "2 weeks", "series": "Store"}
    found = auto(data, "1 week", pretrained=False, change=change)
    assert found.settings.horizon == 14 and len(found.forecast) == 28
    assert found.settings.series == ["Store"]
    change = {**work.QUICK, "freq": "weekly"}
    found = auto(data, "2 weeks", pretrained=False, change=change)
    # The last whole week of the table ends on Sunday, 26 April.
    assert [str(day)[:10] for day in found.forecast["Date"][:2]] == [
        "2026-05-03",
        "2026-05-10",
    ]
    week = data["Date"].dt.to_period("W")
    real = data.groupby(["Store", week])["Sales"].sum()
    assert found.forecast["forecast"][0] == pytest.approx(
        real["north"].iloc[5:-1].mean(), rel=0.02
    )


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"freq": "fortnightly"}, "freq cannot be 'fortnightly'. Calendar"),
        ({"freq": 1.5}, "freq cannot be 1.5"),
        ({"horizon": "soon"}, "Cannot read the horizon 'soon'"),
        ({"horizon": 0}, "horizon must be a positive"),
        ({"horizon": 2.5}, "horizon must be a positive"),
        ({"horizon": None}, "horizon must be a positive"),
        ({"season": "7"}, "season cannot be '7'"),
        ({"level": 95}, "level cannot be 95. Share of outcomes"),
        ({"trust": "yes"}, "trust cannot be 'yes'"),
        ({"horizons": 7}, "Unknown settings"),
    ],
)
def test_a_wrong_change_is_explained(settings, change, said):
    data = work.sales(120).assign(Price=1.0)
    with pytest.raises(ValueError, match=said):
        auto(data, 7, target="Sales", pretrained=False, change=change)
    with pytest.raises(ValueError, match=said):
        advanced(data, settings, progress=False, **change)


def test_saved_settings_take_another_horizon(tmp_path):
    data = work.sales(120)
    saved = tmp_path / "settings.json"
    first = auto(data, 7, pretrained=False, change=work.QUICK).settings
    first.save(saved)
    again = advanced(data, saved, horizon="4 weeks")
    fresh = auto(data, "4 weeks", pretrained=False, change=work.QUICK)
    # The past dates to test on must fit the new horizon, too.
    assert again.settings == fresh.settings
    assert again.settings.min_history > first.min_history
    reasons = again.choices.set_index("setting")["reason"]
    assert reasons["horizon"] == "you chose it"
    assert reasons["windows"] == "chosen again for the new horizon"
    assert reasons["season"] == "from the saved settings"
    fixed = {"horizon": 5, "windows": 3, "calibration_windows": 4}
    mine = advanced(data, saved, **fixed).settings
    assert (mine.windows, mine.calibration_windows) == (3, 4)
    assert mine.min_history == 12 + 7 * 5


def test_saved_settings_do_not_fit_another_calendar(settings):
    data = work.sales(120).assign(Price=1.0)
    with pytest.raises(ValueError, match="for the calendar D. For W-SUN"):
        advanced(data, settings, freq="weekly")
    # Another name of the same calendar changes nothing.
    assert len(advanced(data, settings, freq="daily").forecast) == 14
