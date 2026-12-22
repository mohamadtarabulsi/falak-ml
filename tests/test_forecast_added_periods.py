# SPDX-License-Identifier: SUL-1.0
"""What the other columns hold in periods that get a zero for no rows."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_trials
from falak_ml.forecast import _blank_marks

_AHEAD = 7
_QUICK = {
    "preset": None,
    "models": ["seasonal", "ridge"],
    "trust": "none",
    "windows": 2,
    "calibration_windows": 3,
}


@pytest.fixture(autouse=True, scope="module")
def fixture_one_judge():
    """Lets one quick model decide whether an input helps."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_auto_trials, "_POOLED", ("ridge",))
        yield


def _days(count=60):
    """Marks days with a promotion, and days on which anything was sold."""
    rng = np.random.default_rng(5)
    dates = pd.date_range("2026-01-05", periods=count)
    promo, sold = rng.random(count) < 0.3, rng.random(count) > 0.25
    sold[[0, -1]] = True
    return pd.DataFrame({"ds": dates, "promo": promo, "sold": sold})


@pytest.mark.parametrize(
    ("mark", "kind", "says"),
    [
        ("yes", None, True),
        (1, None, True),
        (1, "Int64", True),
        (True, object, True),
        (True, "boolean", True),
        (5, None, False),
        ("no", None, False),
    ],
)
def test_a_rare_blank_says_no_beside_a_mark(mark, kind, says):
    marked = pd.Series(np.arange(60) % 3 > 0)
    values = pd.Series(mark, marked.index, dtype=kind).where(marked)
    assert _blank_marks.means_no(values) == says
    assert not _blank_marks.means_no(values.dropna())


def _filled(rows):
    """Adds up two orders for each row, with zero for days without any."""
    clean = forecast.clean_data(
        pd.concat([rows, rows]), combine="sum", empty=0, fix="none"
    )
    return clean.data


@pytest.mark.parametrize("mark", ["yes", "x", 1, True, "Spring"])
def test_a_day_without_rows_has_no_promotion(mark):
    days = _days()
    values = pd.Series(mark, days.index, dtype=object).where(days["promo"])
    rows = days[["ds"]].assign(unique_id="a", y=5.0, Promo=values)
    data = _filled(rows[days["sold"]])
    assert data["y"].tolist() == [10.0 * sold for sold in days["sold"]]
    expected = days["promo"] & days["sold"]
    assert data["Promo"].notna().tolist() == expected.tolist()
    # The rows of the table keep their blanks, also without any day to add.
    data = _filled(rows)
    assert data["Promo"].notna().tolist() == days["promo"].tolist()


def test_a_day_without_rows_keeps_the_price_before_it():
    days = _days()
    price = pd.Series(np.arange(60) // 9 + 9.5)
    answer = pd.Series(np.where(days["promo"], "yes", "no"))
    price[[20, 21]] = np.nan
    rows = days[["ds"]].assign(unique_id="a", y=5.0, Price=price, Says=answer)
    data = _filled(rows[days["sold"]])
    for name, values in (("Price", price), ("Says", answer)):
        carried = values.where(days["sold"]).ffill()
        expected = values.where(days["sold"], carried)
        pd.testing.assert_series_equal(data[name], expected, check_names=False)


def test_a_mark_of_a_whole_store_stays_in_every_row():
    rows = _days().query("sold").assign(y=5.0)
    rows = rows.drop(columns=["promo", "sold"])
    stores = [
        rows.assign(unique_id=name, Parking=mark, Region=region)
        for name, mark, region in (("a", "x", "N"), ("b", None, "S"))
    ]
    data = _filled(pd.concat(stores)).fillna("")
    found = data.groupby("unique_id")[["Parking", "Region"]].agg(set)
    assert found.loc["a"].tolist() == [{"x"}, {"N"}]
    assert found.loc["b"].tolist() == [{""}, {"S"}]


def _shops(mark):
    """Sales of two shops that rise by half on marked days, and the truth."""
    dates = pd.date_range("2026-02-02", periods=70 + _AHEAD)
    rng = np.random.default_rng(3)
    parts = []
    for size, store in enumerate(("north", "south"), 1):
        promo = rng.random(len(dates)) < 0.25
        promo[[0, -4]], promo[-6:-4] = True, False
        truth = 100 * size * (1 + 0.5 * promo)
        part = pd.DataFrame({"Date": dates, "Store": store, "Truth": truth})
        part["Sales"] = truth + rng.normal(size=len(dates))
        part["Promo"] = pd.Series(mark, part.index, dtype=object).where(promo)
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    ahead = table["Date"] >= dates[70]
    table["Sales"] = table["Sales"].mask(ahead)
    return table, table.pop("Truth")


@pytest.mark.parametrize(
    ("mark", "shares", "change"),
    [("yes", (0.7, 0.3), {}), (1, (0.7, 0.3), {}), ("x", (1,), {"empty": 0})],
)
def test_promotions_marked_in_a_list_of_orders_are_used(
    tmp_path, mark, shares, change
):
    table, truth = _shops(mark)
    parts = [table.assign(Sales=table["Sales"] * share) for share in shares]
    path = tmp_path / "orders.csv"
    pd.concat(parts).to_csv(path, index=False)
    result = forecast.auto(
        path,
        _AHEAD,
        series="Store",
        quality="fast",
        pretrained=False,
        change={**_QUICK, **change},
    )
    assert result.settings.empty == 0
    assert result.settings.known == [f"Promo={mark}"]
    result.settings.save(tmp_path / "settings.json")
    again = forecast.advanced(path, tmp_path / "settings.json")
    for rows in (result.forecast, again.forecast):
        rows = rows.merge(table.assign(Truth=truth), on=["Store", "Date"])
        assert len(rows) == 2 * _AHEAD
        np.testing.assert_allclose(rows["forecast"], rows["Truth"], rtol=0.1)
