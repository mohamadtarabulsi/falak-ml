# SPDX-License-Identifier: SUL-1.0
"""What the columns beside a prediction hold."""

import pathlib

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from tests import prediction_work


@pytest.fixture(autouse=True)
def fixture_quick(monkeypatch):
    """Trains one model only."""
    prediction_work.only_linear(monkeypatch)


def _members():
    """One in ten leaves, mostly those with few visits."""
    rng = np.random.default_rng(8)
    frame = pd.DataFrame({"Visits": rng.integers(0, 20, 900)})
    chance = 1 / (1 + np.exp(0.6 + 0.25 * frame["Visits"]))
    frame["Left"] = np.where(rng.random(900) < chance, "Yes", "No")
    frame.loc[700:, "Left"] = ""
    return frame


def test_the_members_at_risk_have_the_highest_chance_of_yes(tmp_path):
    """Everybody is predicted to stay, yet some may well leave."""
    found = prediction_work.predict(tmp_path, _members(), "Left")
    table = prediction_work.saved(found)
    assert list(table) == [
        "Visits",
        "predicted Left",
        "chance of No",
        "chance of Yes",
    ]
    np.testing.assert_allclose(
        table["chance of No"], 1 - table["chance of Yes"]
    )
    first = table.sort_values("chance of Yes", ascending=False).head(20)
    assert first["Visits"].max() <= 3 and first["predicted Left"].eq("No").all()
    assert "chance of" in found["files"]["predictions.csv"]
    assert "'chance of'" in found["next"]


def test_numbers_are_described_without_chances(tmp_path):
    frame, _ = prediction_work.houses(lambda price: f"{price:.0f}")
    found = prediction_work.predict(tmp_path, frame, "Price")
    assert "chance" not in found["files"]["predictions.csv"] + found["next"]
    assert "range" in found["files"]["predictions.csv"]


_LONG = "The customer has asked for the contract to end by the last of the"


@pytest.mark.parametrize(
    "answers, shown",
    [
        (
            [f"{_LONG} month", f"{_LONG} year", "Open"],
            [
                "by the last of the month",
                "by the last of the year",
                "Open",
            ],
        ),
        # Even the ends can be the same.
        (
            [f"{_LONG} month, or {word} {_LONG}" for word in ("not", "yes")],
            ["(1)", "(2)"],
        ),
    ],
)
def test_long_answers_have_a_chance_each(tmp_path, answers, shown):
    rng = np.random.default_rng(3)
    size = rng.integers(0, 10 * len(answers), 300)
    noise = rng.integers(-3, 4, 300)
    kinds = (size + noise).clip(0, 10 * len(answers) - 1) // 10
    frame = pd.DataFrame({"Size": size, "Kind": np.array(answers)[kinds]})
    frame.loc[250:, "Kind"] = ""
    found = prediction_work.predict(tmp_path, frame, "Kind")
    table = prediction_work.saved(found)
    model = pathlib.Path(found["from_file"]["folder"]) / "model.falak"
    predictor = tables.TablePredictor.load(model, trusted=True)
    chances = predictor.predict_chances(table[["Size"]])
    assert set(chances) == set(answers) and len(table.columns) == 2 + len(shown)
    for label, end in zip(answers, shown):
        place = 2 + list(chances).index(label)
        np.testing.assert_allclose(table.iloc[:, place], chances[label])
        name = table.columns[place]
        assert name.startswith("chance of ") and len(name) <= 80
        assert name.endswith(end)


@pytest.mark.parametrize("count", [5, 6])
def test_many_answers_share_one_column(tmp_path, count):
    """Its name says that it is the chance of the predicted answer."""
    frame = pd.DataFrame({"Size": np.arange(40 * count) % (10 * count)})
    noise = np.random.default_rng(0).integers(-4, 5, len(frame))
    kinds = (frame["Size"] + noise).clip(0, 10 * count - 1) // 10
    frame["Kind"] = [f"kind {number}" for number in kinds]
    frame["chance of kind 0"] = "mine"
    truth = frame["Kind"][30 * count :].tolist()
    frame.loc[30 * count :, "Kind"] = ""
    found = prediction_work.predict(tmp_path, frame, "Kind")
    table = prediction_work.saved(found)
    assert table["chance of kind 0"].eq("mine").all()
    model = pathlib.Path(found["from_file"]["folder"]) / "model.falak"
    predictor = tables.TablePredictor.load(model, trusted=True)
    chances = predictor.predict_chances(table[["Size", "chance of kind 0"]])
    if count == 5:
        # The names of all new columns change if one of them is taken.
        names = [f"new chance of kind {number}" for number in range(5)]
        np.testing.assert_allclose(table[names], chances)
        assert (table["new predicted Kind"] == truth).mean() > 0.5
    else:
        name = "chance that this prediction is right"
        np.testing.assert_allclose(table[name], chances.max(axis=1))
        assert name in found["files"]["predictions.csv"]
        assert "any other answer" in found["next"]
        assert (table["predicted Kind"] == truth).mean() > 0.5


@pytest.mark.parametrize("lowest", [0, -40])
def test_amounts_stay_above_zero_unless_one_is_below(tmp_path, lowest):
    """A straight line through skewed amounts starts below zero."""
    rng = np.random.default_rng(7)
    count = rng.integers(1, 60, 300)
    paid = (count**2 / 40 * rng.lognormal(1.5, 0.8, 300)).round(2) + lowest
    frame = pd.DataFrame({"Count": count, "Paid": paid})
    frame.loc[200:, "Paid"] = np.nan
    table = prediction_work.saved(
        prediction_work.predict(tmp_path, frame, "Paid")
    )
    names = ["Paid low", "predicted Paid", "Paid high"]
    if lowest == 0:
        assert table[names].min().tolist()[:2] == [0, 0]
    else:
        assert table["Paid low"].min() < paid.min()
    assert (table[names].diff(axis=1).iloc[:, 1:] >= 0).all(axis=None)
    inside = (table["Paid low"] <= paid[200:]) & (
        paid[200:] <= table["Paid high"]
    )
    assert 0.7 < inside.mean() < 0.95
