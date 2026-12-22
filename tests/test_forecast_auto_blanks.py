# SPDX-License-Identifier: SUL-1.0
"""Inputs of automatic mode with blank cells, such as unmarked promotions."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _auto_inputs
from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _auto_trials

_DAYS, _AHEAD = 70, 7


def _shops(stores=("north", "south")):
    """Sales that rise by half on some days, and which days these are."""
    dates = pd.date_range("2026-02-02", periods=_DAYS + _AHEAD)
    rng = np.random.default_rng(3)
    parts = []
    for size, store in enumerate(stores, 1):
        promo = rng.random(len(dates)) < 0.3
        promo[[0, -4]] = True
        promo[-6:-4] = False
        sales = 100 * size * (1 + 0.5 * promo) + rng.normal(size=len(dates))
        sales[_DAYS:] = np.nan
        part = {"Date": dates, "Store": store, "Sales": sales, "Promo": promo}
        parts.append(pd.DataFrame(part))
    table = pd.concat(parts, ignore_index=True)
    return table.drop(columns="Promo"), table["Promo"]


def _sorted(table):
    """Gives every column its role without training."""
    data = _auto_plan.rows(_auto_plan.Plan(), table)[0].data
    ahead = _auto_dates.ahead(
        data, data, freq="D", horizon=_AHEAD, max_gap=7, skip_closed=True
    )
    last = data.loc[data["y"].notna(), "ds"].max()
    return _auto_inputs.sort(data, last, ahead)


@pytest.fixture(autouse=True, scope="module")
def fixture_one_judge():
    """Lets one quick model decide whether an input helps."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_auto_trials, "_POOLED", ("ridge",))
        yield


@pytest.mark.parametrize(("mark", "suffix"), [("yes", "csv"), (1, "xlsx")])
def test_a_blank_promotion_counts_as_none(tmp_path, mark, suffix):
    if suffix == "xlsx":
        pytest.importorskip("openpyxl")
    table, promo = _shops()
    path = tmp_path / f"shops.{suffix}"
    marked = table.assign(Promo=pd.Series(mark, table.index).where(promo))
    kind = "csv" if suffix == "csv" else "excel"
    getattr(marked, f"to_{kind}")(path, index=False)
    change = {"preset": None, "models": ["seasonal", "ridge"], "trust": "none"}
    options = {"windows": 2, "calibration_windows": 3}
    result = forecast.auto(
        path, 7, quality="fast", pretrained=False, change={**change, **options}
    )
    said = " ".join(str(result).split())
    assert "Promo (filled in for every future date. A blank in Promo" in said
    assert result.settings.known == [f"Promo={mark}"]
    result.settings.save(tmp_path / "settings.json")
    again = forecast.advanced(path, tmp_path / "settings.json")
    level = np.repeat([100, 200], _DAYS + _AHEAD)
    marked["Truth"] = level * (1 + 0.5 * promo)
    for rows in (result.forecast, again.forecast):
        rows = rows.merge(marked, on=["Store", "Date"])
        assert len(rows) == 2 * _AHEAD
        np.testing.assert_allclose(rows["forecast"], rows["Truth"], rtol=0.1)


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_names_of_promotions_are_used_beside_blanks(blank):
    table, promo = _shops()
    names = np.where(table["Date"] < "2026-03-10", "Spring", "Easter")
    found = _sorted(table.assign(Promo=np.where(promo, names, blank)))
    assert found.known == ["Promo=Easter", "Promo=Spring"]
    assert not found.skipped
    assert found.blanks == {"Promo": "A blank in Promo counts as no"}


def test_blank_plans_say_how_they_were_read():
    table, promo = _shops()
    table["Promo"] = pd.Series("yes", table.index).where(promo)
    table["Open"] = pd.Series("yes", table.index).where(table.index % 9 > 0)
    table.loc[table["Sales"].isna(), ["Promo", "Open"]] = None
    found = _sorted(table)
    # A column that is rarely blank looks like a plan that is not ready yet.
    assert (found.known, found.past) == (["Promo=yes"], ["Open=yes"])
    assert found.blanks == {
        "Promo": "A blank in Promo counts as no, also on all future dates. "
        "Fill in what is planned there"
    }
    # Without rows ahead there is no plan.
    found = _sorted(table.dropna(subset="Sales"))
    assert (found.known, found.past) == ([], ["Promo=yes", "Open=yes"])


def test_blank_amounts_are_not_zero():
    table, promo = _shops()
    size = len(table)
    table["Price"] = pd.Series(np.arange(size) % 5 + 9.5).where(~promo)
    table["Discount"] = pd.Series(np.arange(size) % 3 + 10).where(promo)
    table["Fee"] = pd.Series(9.99, table.index).where(~promo)
    table["Answer"] = pd.Series("no", table.index).where(~promo)
    answer = np.where(table.index % 9 == 0, "yes", "no")
    table["Sure"] = pd.Series(answer).where(table.index % 3 == 0)
    found = _sorted(table)
    assert not found.flags
    assert found.past == ["Price"]
    assert found.skipped.pop("Price").startswith("future values not used")
    assert found.skipped == {
        "Discount": "not used, as it is mostly blank. Write 0 where a blank "
        "means none",
        "Fee": "not used, as it is always the same",
        "Answer": "not used, as it is always the same",
        "Sure": "not used, as it is mostly blank",
    }


def test_a_gap_in_a_plan_is_named():
    table, promo = _shops()
    table["Promo"] = np.where(promo, "yes", "no")
    ahead = table["Store"].eq("south") & table["Date"].gt("2026-04-15")
    first = ahead & table["Date"].eq("2026-04-16")
    said = (
        "future values not used, as they are missing for south on 2026-04-16"
        "{}. Fill in every date to forecast to use them"
    )
    for rows, more in ((ahead, " and in 3 more"), (first, "")):
        for part in (
            table.assign(Promo=table["Promo"].mask(rows)),
            table.assign(Promo=table["Promo"].mask(rows, "")),
            table[~rows],
        ):
            found = _sorted(part)
            assert (found.known, found.past) == ([], ["Promo=yes"])
            assert found.skipped == {"Promo": said.format(more)}
    alone = table[table["Store"].eq("south") & ~first].drop(columns="Store")
    assert "missing on 2026-04-16. Fill" in _sorted(alone).skipped["Promo"]
