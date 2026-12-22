# SPDX-License-Identifier: SUL-1.0
"""Tests the methods that need an optional library."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import recommend
from falak_ml.recommend import _context
from falak_ml.recommend import _events
from falak_ml.recommend import _factors
from falak_ml.recommend import _sequence


def _tastes(seed=0, count=5_000) -> pd.DataFrame:
    """Gives each of four groups of customers its own 40 products."""
    rng = np.random.default_rng(seed)
    customer = rng.integers(0, 250, count)
    own = customer % 4 * 40 + rng.integers(0, 40, count)
    item = np.where(rng.random(count) < 0.9, own, rng.integers(0, 160, count))
    return pd.DataFrame(
        {"customer": customer, "item": item, "time": np.arange(count)}
    )


def _rounds(seed=0, customers=150, length=30) -> pd.DataFrame:
    """Lets each customer walk through 30 items in the same order."""
    rng = np.random.default_rng(seed)
    start = rng.integers(0, 30, customers)[:, None]
    item = (start + np.arange(length)) % 30
    lost = rng.random(item.shape) < 0.1
    item = np.where(lost, rng.integers(0, 30, item.shape), item)
    who, step = np.indices(item.shape)
    return pd.DataFrame(
        {"customer": who.ravel(), "item": item.ravel(), "time": step.ravel()}
    )


@pytest.mark.parametrize("name", ["als", "bpr"])
def test_factors_find_the_planted_taste(name):
    pytest.importorskip("implicit")
    model = recommend.Recommender().fit(_tastes(), [name])
    assert model.leaderboard()["model"].iat[0] == name
    lists = model.recommend(range(100), count=5)
    # Guessing would be right a quarter of the time.
    assert (lists["item"] // 40 == lists["customer"] % 4).mean() > 0.8
    assert lists["reason"].str.startswith("People who chose").mean() > 0.9
    # The same seed gives the same lists.
    again = recommend.Recommender().fit(_tastes(), [name])
    pd.testing.assert_frame_equal(again.recommend(range(100), 5), lists)
    assert model.recommend("new", 1)["reason"].iat[0].startswith("Popular")


def test_als_solves_its_equations():
    pytest.importorskip("implicit")
    context = _context.Context(_events.read(_tastes(), {})[0])
    found = _factors.Als(factors=7, weight=10.0).fit(context)
    assert found.items.shape == (160, 7)
    liked = context.liked.toarray()
    # The library solves for the items last, so their equations hold.
    left = found.customers
    for item in range(5):
        weights = 1 + 10 * liked[:, item]
        table = (left.T * weights) @ left + 0.05 * np.eye(7)
        slow = np.linalg.solve(table, left.T @ (weights * liked[:, item]))
        np.testing.assert_allclose(found.items[item], slow, atol=0.02)


def test_order_of_choices_decides_what_is_next():
    pytest.importorskip("torch")
    events = _rounds()
    context = _context.Context(_events.read(events, {})[0])
    fitted = _sequence.Next(length=12, epochs=15).fit(context)
    log = context.log
    picks = fitted.scores(np.arange(log.shape[0])).top(np.full(log.shape[0], 1))
    # The blank customer gets nothing.
    assert list(picks.row) == list(range(len(log.customers)))
    latest = events.groupby("customer")["item"].last()
    right = (latest.loc[log.customers[picks.row]].to_numpy() + 1) % 30
    assert (log.items[picks.item] == right).mean() > 0.8


def test_pieces_of_histories_keep_the_order():
    events = pd.DataFrame(
        {
            "customer": [1, 1, 2, 1, 1, 1],
            "item": ["a", "b", "a", "c", "d", "e"],
            "time": range(6),
        }
    )
    context = _context.Context(_events.read(events, {})[0])
    histories = _sequence.Histories.read(context)
    choices, answers = histories.lessons(3)
    # Items count from 1 in the order they came: a, b, c, d, e.
    assert choices.tolist() == [[1, 2, 3], [4, 5, 0], [1, 0, 0]]
    assert answers.tolist() == [[2, 3, 4], [5, 0, 0], [0, 0, 0]]
    latest, counts = histories.latest(3, 3)
    assert latest.tolist() == [[3, 4, 5], [1, 0, 0], [0, 0, 0]]
    assert counts.tolist() == [3, 1, 0]


@pytest.mark.parametrize(
    ("name", "library", "extra"),
    [
        ("als", "implicit", "recommend"),
        ("bpr", "implicit", "recommend"),
        ("sasrec", "torch", "recommend-order"),
    ],
)
def test_missing_libraries_say_what_to_install(
    monkeypatch, name, library, extra
):
    loaded = [key for key in sys.modules if key.split(".")[0] == library]
    for key in {library, *loaded}:
        monkeypatch.setitem(sys.modules, key, None)
    words = rf"pip install 'falak-ml\[{extra}\]'"
    with pytest.raises(ImportError, match=words):
        recommend.Recommender().fit(_tastes(), [name])
    table = recommend.models().set_index("name")
    assert table["extra"][name] == extra and not table["default"][name]
