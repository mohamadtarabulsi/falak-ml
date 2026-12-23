# SPDX-License-Identifier: SUL-1.0
"""Known rows and rows to predict that come from different programs."""

import numpy as np
import pandas as pd
import pytest

from tests import prediction_work


@pytest.fixture(autouse=True)
def fixture_quick(monkeypatch):
    """Trains one model only."""
    prediction_work.only_linear(monkeypatch)


def _run(folder, known, new):
    """Learns the column Cost from an Excel file and predicts CSV rows."""
    pytest.importorskip("openpyxl")
    known.to_excel(folder / "known.xlsx", index=False)
    new.to_csv(folder / "new.csv", index=False, sep=";")
    return prediction_work.learn(
        folder / "known.xlsx", "Cost", new_rows=str(folder / "new.csv")
    )


def _comma(value):
    return f"{value:.1f}".replace(".", ",")


@pytest.mark.parametrize("share", [False, True], ids=["number", "percent"])
def test_a_german_file_after_one_from_excel(tmp_path, share):
    rng = np.random.default_rng(1)
    size = rng.uniform(1, 60, 130).round(1)
    cost = 5 + 3 * size + rng.normal(0, 15, 130)
    given = size / 100 if share else size
    new = [_comma(x) + " %" * share for x in size[100:]]
    found = _run(
        tmp_path,
        pd.DataFrame({"Size": given, "Kind": 1, "Cost": cost})[:100],
        pd.DataFrame({"Size": new, "Kind": 1}),
    )
    guess = prediction_work.saved(found)["predicted Cost"]
    assert (guess - cost[100:]).abs().mean() < 20
    assert not prediction_work.checks(found)
    assert ("percent signs" in prediction_work.notes(found)) == share


def test_days_and_months_of_a_german_file(tmp_path):
    days = pd.Series(pd.date_range("2025-01-01", periods=360))
    noise = np.random.default_rng(1).normal(0, 60, 360)
    cost = days.dt.day_of_year * 2 + noise
    frame = pd.DataFrame({"Day": days, "Cost": cost})
    pick = np.random.default_rng(0).permutation(360)
    known, new = frame.iloc[pick[:300]], frame.iloc[pick[300:]]
    write = new["Day"].dt.strftime
    guesses = []
    for form in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y"):
        found = _run(tmp_path, known, pd.DataFrame({"Day": write(form)}))
        guesses.append(prediction_work.saved(found)["predicted Cost"])
        assert not prediction_work.checks(found)
    assert (guesses[0] - new["Cost"].to_numpy()).abs().mean() < 70
    pd.testing.assert_series_equal(guesses[1], guesses[0])
    pd.testing.assert_series_equal(guesses[2], guesses[0])
    # Without a day after the 12th, nobody can tell.
    early = pd.DataFrame({"Day": ["10/12/2025", "05/04/2025"]})
    assert prediction_work.checks(_run(tmp_path, known, early)) == (
        "- 10/12/2025 in Day was read as 12 October 2025. If the day comes "
        "first, write such dates like 2025-12-10"
    )


@pytest.mark.parametrize(
    "known, named",
    [
        (np.arange(100) * 37 % 1250, True),
        (np.arange(100) * 37 % 1250 / 8, True),
        ([f"{x / 8} t" for x in range(100)], False),
    ],
    ids=["whole", "fractions", "text"],
)
def test_a_point_that_nothing_explains_is_pointed_out(tmp_path, known, named):
    """Text with other decimals shows what the point means, but Excel can't."""
    frame = pd.DataFrame({"Load": known, "Cost": np.arange(100) * 1.5})
    found = _run(tmp_path, frame, pd.DataFrame({"Load": ["1.019", "1.203"]}))
    assert prediction_work.checks(found) == (
        "- The point in numbers such as 1.019 in Load was read as a decimal "
        "point. If it separates thousands, remove it"
        if named
        else ""
    )


@pytest.mark.parametrize("unit", ["", " kg", " EUR"])
def test_thousands_are_asked_about_with_a_unit_too(tmp_path, unit):
    """All machines weigh more than a ton, so no number shows the thousands."""
    rng = np.random.default_rng(5)
    power = rng.uniform(5, 60, 130).round(1)
    weight = (2000 + 130 * power + rng.normal(0, 150, 130)).round()
    written = [f"{x:,.0f}{unit}".replace(",", ".") for x in weight]
    frame = pd.DataFrame({"Power": power, "Weight": written})
    frame.loc[100:, "Weight"] = ""
    note = (
        f"- The point in numbers such as {written[0].split()[0]} in Weight was "
        "read as a decimal point. If it separates thousands, remove it"
    )
    found = prediction_work.predict(tmp_path, frame, "Weight")
    assert prediction_work.checks(found) == note
    # It is the same for an input.
    frame["Weight"] = written
    frame["Power"] = frame["Power"].astype(object).where(frame.index < 100, "")
    found = prediction_work.predict(tmp_path, frame, "Power")
    assert prediction_work.checks(found) == note


def test_another_currency_in_the_new_rows_is_pointed_out(tmp_path):
    rng = np.random.default_rng(5)
    paid = rng.uniform(5, 60, 130).round()
    frame = pd.DataFrame({"Paid": [f"€{x:.0f}" for x in paid], "Kind": 1})
    frame["Fee"] = 3 * paid + rng.normal(0, 9, 130)
    known, new = frame[:100], frame[100:].drop(columns="Fee")
    found = prediction_work.predict(tmp_path, known, "Fee", new)
    assert not prediction_work.checks(found)
    new["Paid"] = new["Paid"].str.replace("€", "HUF ")
    found = prediction_work.predict(tmp_path, known, "Fee", new)
    assert prediction_work.checks(found) == (
        "- Paid holds amounts in € and HUF, which were read as if they were "
        "the same. Write all in one currency"
    )
