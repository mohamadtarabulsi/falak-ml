# SPDX-License-Identifier: SUL-1.0
"""Tests how table predictions treat equal rows and rows about one customer."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import tables
from falak_ml.tables import _repeats

_MODELS = {
    "forest": ensemble.RandomForestClassifier(
        60, min_samples_leaf=3, random_state=0
    )
}


def _noise(count: int, seed: int = 0) -> pd.DataFrame:
    """Makes inputs that say nothing about the answer."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, count),
            "bill": rng.normal(60, 15, count).round(1),
            "calls": rng.poisson(2, count),
            "left": rng.permutation(np.arange(count) % 2),
        }
    )


def _customers(count: int = 100, each: int = 6, own: bool = False):
    """Makes monthly rows whose answer belongs to the customer or the row."""
    rng = np.random.default_rng(1)
    base = _noise(count).drop(columns="calls")
    rows = np.repeat(np.arange(count), each)
    frame = base.iloc[rows].reset_index(drop=True)
    frame.insert(0, "customer", rng.permutation(count)[rows] + 500)
    frame["bill"] = (frame["bill"] + rng.normal(0, 1, len(rows))).round(1)
    if own:
        chance = 1 / (1 + np.exp(10 - frame["age"] / 5))
        frame["left"] = (rng.random(len(rows)) < chance).astype(int)
    return frame.sample(frac=1, random_state=0, ignore_index=True)


def _fit(frame, target="left", models=None, **options):
    model = tables.TablePredictor(target, **options)
    return model.fit(frame, models or _MODELS, n_jobs=1)


@pytest.mark.parametrize("numbered", [False, True])
def test_copies_stay_on_one_side_of_each_test(numbered):
    """Copied noise can't be predicted, however often a model saw it."""
    rows = np.random.default_rng(2).integers(0, 150, 600)
    data = _noise(150).iloc[rows].reset_index(drop=True)
    if numbered:
        data.insert(0, "order", range(7000, 11200, 7))
    model = _fit(data)
    folds = model.held_out_predictions().set_index("row")["fold"]
    assert folds.groupby(rows[folds.index]).nunique().eq(1).all()
    assert folds.nunique() == 5
    assert not model.beats_guess()
    said = " ".join(model.doubts())
    assert "of 600 rows equal another row" in said
    assert ("apart from order." in said) == numbered
    count = int((np.bincount(rows)[rows] > 1).sum())
    assert f"{count} of 600" in said


def test_copies_join_the_groups_of_the_user():
    data = _noise(150).iloc[np.repeat(np.arange(150), 2)]
    data = data.reset_index(drop=True)
    shops = np.random.default_rng(4).integers(0, 40, 300)
    # The copies of the first ten rows lie in two shops.
    data["shop"] = np.where(np.arange(300) < 20, shops, shops[::2].repeat(2))
    model = _fit(data, group="shop")
    held = model.held_out_predictions().set_index("row")["fold"].sort_index()
    assert held.groupby(np.arange(300) // 2).nunique().eq(1).all()
    assert held.groupby(data["shop"].to_numpy()).nunique().eq(1).all()


def test_copies_that_leave_nothing_to_test_are_only_reported():
    """Every row with one of the answers is a copy of the same row."""
    data = _noise(200).assign(left=0)
    data.loc[:29] = data.iloc[[0]].assign(left=1).to_numpy()
    model = _fit(data)
    assert "too many to keep on one side" in " ".join(model.doubts())


@pytest.mark.parametrize("kind", ["linked words", "few numbers"])
def test_equal_rows_by_chance_are_no_copies(kind):
    """Few different values repeat in any table, also if they are linked."""
    rng = np.random.default_rng(5)
    if kind == "few numbers":
        frame = pd.DataFrame(rng.integers(0, 5, (3000, 3)), columns=list("abc"))
    else:
        first = rng.integers(0, 4, 3000)
        frame = pd.DataFrame(
            {name: first + (rng.random(3000) < 0.05) for name in "abcdef"}
        )
    assert frame.duplicated().mean() > 0.5
    assert _repeats.copies(frame, rng.integers(0, 2, 3000)) is None


def test_a_few_equal_rows_change_nothing():
    data = pd.concat([_noise(600), _noise(600).iloc[:4]], ignore_index=True)
    assert _repeats.copies(data[["age", "bill"]], data["left"]) is None


def test_answers_that_belong_to_a_customer_raise_a_question():
    """A model that recognizes customers says nothing about a new one."""
    data = _customers()
    said = [text for text in _fit(data).doubts() if "for a new one" in text]
    assert len(said) == 1
    assert "Name customer as the group" in said[0]
    known, new = said[0].split("log loss ")[1].split(" for a customer")[0], 0.6
    assert float(known) < 0.3
    assert float(said[0].split("but ")[1].split()[0]) > new
    grouped = _fit(data, group="customer")
    assert not grouped.beats_guess()
    assert not any("for a new one" in text for text in grouped.doubts())


def test_customers_with_an_answer_per_row_raise_no_question():
    model = _fit(_customers(own=True))
    assert model.beats_guess()
    assert not any("for a new one" in text for text in model.doubts())


@pytest.mark.parametrize("text", [False, True])
def test_the_column_that_names_the_customer_is_found(text):
    data = _customers().drop(columns="left")
    if text:
        data["customer"] = "C-" + data["customer"].astype(str)
    assert _repeats.unit(data) == "customer"
    large = pd.concat(
        [
            data.assign(customer=data["customer"].astype(str) + f"/{part}")
            for part in range(40)
        ],
        ignore_index=True,
    )
    assert _repeats.unit(large) == "customer"
    assert _repeats.unit(_noise(600)) is None
