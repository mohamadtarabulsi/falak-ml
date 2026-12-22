# SPDX-License-Identifier: SUL-1.0
"""Inputs known ahead in tables with missing rows."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import advanced, auto

# Two quick models keep these runs short.
_QUICK = {"preset": None, "models": ["seasonal", "ridge"], "trust": "none"}


def _plan(stores=("north", "south"), ahead=7):
    """Sales that rise by half on days with a promotion, planned ahead."""
    dates = pd.date_range("2026-01-01", periods=100 + ahead)
    parts = []
    for size, store in enumerate(stores, 1):
        rng = np.random.default_rng(size)
        promo = rng.random(len(dates)) < 0.3
        sales = 100 * size * (1 + 0.5 * promo) + rng.normal(size=len(dates))
        sales[100:] = np.nan
        part = {"Date": dates, "Store": store, "Sales": sales, "Promo": promo}
        parts.append(pd.DataFrame(part))
    table = pd.concat(parts, ignore_index=True)
    return table.assign(Promo=np.where(table["Promo"], "yes", "no"))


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
    size = table["Store"].map({"north": 100, "south": 200, "west": 300})
    truth = size * np.where(table["Promo"].eq("yes"), 1.5, 1)
    np.testing.assert_allclose(table["forecast"], truth, rtol=0.1)


def test_a_day_without_a_row_keeps_the_input(settings):
    data = _plan()
    hole = data["Store"].eq("north") & data["Date"].eq("2026-03-10")
    result = _run(data[~hole])
    assert result.settings.known == ["Promo=yes"]
    _follows(result, data)
    _follows(advanced(data[~hole], settings), data)


@pytest.mark.parametrize("planned", [False, True])
def test_a_store_that_closed_for_good_needs_no_plan(planned):
    data = _plan(("north", "south", "west"))
    gone = data["Store"].eq("west") & data["Date"].gt("2026-03-01")
    if planned:
        data["Sales"] = data["Sales"].mask(gone)
    result = _run(data if planned else data[~gone])
    assert result.settings.keep_ended
    assert result.settings.known == ["Promo=yes"]
    assert set(result.forecast["Store"]) == {"north", "south"}
    _follows(result, data)
