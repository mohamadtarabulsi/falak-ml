# SPDX-License-Identifier: SUL-1.0
"""Inputs known ahead in tables with missing rows and unfinished plans."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _auto_trials
from falak_ml.forecast import advanced, auto

# Two quick models and few past dates keep these runs short.
_QUICK = {
    "preset": None,
    "models": ["seasonal", "ridge"],
    "trust": "none",
    "windows": 2,
    "calibration_windows": 4,
}
_FIRST = "2026-04-11"  # First of the seven dates to forecast.


def _plan(stores=("north", "south"), ahead=7):
    """Sales that rise by half on days with a promotion, planned ahead."""
    dates = pd.date_range("2026-02-10", periods=60 + ahead)
    parts = []
    for size, store in enumerate(stores, 1):
        rng = np.random.default_rng(size)
        promo = rng.random(len(dates)) < 0.3
        sales = 100 * size * (1 + 0.5 * promo) + rng.normal(size=len(dates))
        sales[60:] = np.nan
        part = {"Date": dates, "Store": store, "Sales": sales, "Promo": promo}
        parts.append(pd.DataFrame(part))
    table = pd.concat(parts, ignore_index=True)
    return table.assign(Promo=np.where(table["Promo"], "yes", "no"))


@pytest.fixture(autouse=True, scope="module")
def fixture_one_judge():
    """Lets one quick model decide whether an input helps."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_auto_trials, "_POOLED", ("ridge",))
        yield


def _run(data, **change):
    return auto(
        data,
        7,
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
    )


@pytest.fixture(name="settings", scope="module")
def fixture_settings():
    """Settings of a run that uses the promotion."""
    settings = _run(_plan()).settings
    assert settings.known == ["Promo=yes"]
    return settings


def _follows(result, data):
    """Checks that the forecast moves with the planned promotions."""
    table = result.forecast.merge(data, on=["Store", "Date"])
    assert len(table) == len(result.forecast)
    size = table["Store"].map({"north": 100, "south": 200})
    truth = size * np.where(table["Promo"].eq("yes"), 1.5, 1)
    np.testing.assert_allclose(table["forecast"], truth, rtol=0.1)


def test_a_day_without_a_row_keeps_the_input(settings):
    data = _plan()
    hole = data["Store"].eq("north") & data["Date"].eq("2026-03-10")
    result = _run(data[~hole])
    assert result.settings.known == ["Promo=yes"]
    _follows(result, data)
    _follows(advanced(data[~hole], settings), data)
    # A table may also say since when each value was known.
    dated = data[~hole].assign(known_at=pd.Timestamp("2026-01-01"))
    _follows(advanced(dated, settings), data)


@pytest.mark.parametrize("planned", [False, True])
def test_a_store_that_closed_for_good_needs_no_plan(planned):
    data = _plan()
    gone = data["Store"].eq("south") & data["Date"].gt("2026-03-01")
    if planned:
        data["Sales"] = data["Sales"].mask(gone)
    result = _run(data if planned else data[~gone])
    assert result.settings.keep_ended
    assert result.settings.known == ["Promo=yes"]
    assert set(result.forecast["Store"]) == {"north"}
    _follows(result, data)


def test_a_new_store_does_not_stop_the_choice_of_inputs():
    data = _plan(("north", "south", "west", "new"))
    late = data["Store"].eq("new") & data["Date"].lt("2026-04-01")
    result = _run(data[~late])
    # The tests need nearly all days of the other stores.
    assert result.settings.min_history == 56
    assert result.settings.known == ["Promo=yes"]
    assert result.forecast.groupby("Store").size().to_dict() == {
        "new": 7,
        "north": 7,
        "south": 7,
        "west": 7,
    }


def test_a_plan_may_leave_out_closed_days(settings):
    data = _plan()
    closed = data["Store"].eq("north") & data["Date"].dt.day_of_week.eq(6)
    result = _run(data[~closed])
    assert result.settings.known == ["Promo=yes"]
    assert result.forecast.groupby("Store").size().tolist() == [6, 7]
    _follows(result, data)
    # The forecast may also end on a closed day.
    weekend = advanced(data[~closed], settings, horizon=2).forecast
    assert weekend.groupby("Store").size().tolist() == [1, 2]
    with pytest.raises(ValueError, match="north has no Promo on 2026-04-12"):
        advanced(data[~closed], settings, skip_closed=False)


def test_a_plan_that_ends_early_names_the_date_and_two_ways_on(settings):
    data = _plan()
    short = data["Store"].eq("south") & data["Date"].gt("2026-04-13")
    message = (
        "Promo is an input known ahead, but south has no Promo on 2026-04-14. "
        "Fill it in up to 2026-04-17, or ask for a horizon of at most 3"
    )
    blank = data.assign(Promo=data["Promo"].mask(short))
    for table in (data[~short], blank):
        with pytest.raises(ValueError) as error:
            advanced(table, settings)
        assert str(error.value) == message
    assert not _run(blank).settings.known
    assert advanced(data[~short], settings, horizon=3).forecast.shape[0] == 6


def test_a_missing_plan_says_how_to_go_on_without_it(settings):
    data = _plan(("north",), ahead=0)
    message = (
        f"Promo is an input known ahead, but it has no value on {_FIRST}. Fill "
        "it in up to 2026-04-17, or take {} out of the setting known"
    )
    with pytest.raises(ValueError) as error:
        advanced(data, settings)
    assert str(error.value) == message.format(["Promo=yes"])
    assert len(advanced(data, settings, known=[]).forecast) == 7
    # Text with more words has several inputs, which all have to go.
    words = ["big", "none", "small"]
    known = [f"Promo={word}" for word in words]
    data["Promo"] = np.resize(words, len(data))
    with pytest.raises(ValueError) as error:
        advanced(data, settings, known=known, flags={"Promo": words})
    assert str(error.value) == message.format(known)
