# SPDX-License-Identifier: SUL-1.0
"""Tests that events arrive as meant from the tables people have."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import recommend
from falak_ml.recommend import _events
from falak_ml.recommend import _log
from falak_ml.recommend import _worth


def _load(table, items=None, chosen=None, weights=None, goal=None):
    return _events.load(table, items, chosen or {}, weights, goal)


def _table(**columns) -> pd.DataFrame:
    start = {"customer": [1, 2, 1], "item": ["a", "b", "c"], "time": [3, 1, 2]}
    return pd.DataFrame(start | columns)


@pytest.mark.parametrize(
    "names",
    [
        ["user_id", "product_id", "timestamp"],
        ["visitorid", "itemid", "timestamp"],
        ["Customer ID", "StockCode", "InvoiceDate"],
        ["userId", "movieId", "timestamp"],
        ["user_id", "parent_asin", "timestamp"],
    ],
)
def test_usual_names_are_found(names):
    table = _table().set_axis(names, axis=1)
    _, _, columns, _ = _load(table)
    assert list(columns.values()) == names


@pytest.mark.parametrize(
    ("times", "days"),
    [
        (["2026-01-31", "2026-02-01", None], [0, 1, np.nan]),
        ([20260131, 20260201, 20260203], [0, 1, 3]),
        ([1769817600, 1769904000, 1769860800], [0, 1, 0.5]),
        ([1769817600000, 1769904000000, 1769860800000], [0, 1, 0.5]),
        (
            ["2026-01-31 00:00:00 UTC", "2026-02-01 12:00:00 UTC", ""],
            [0, 1.5, np.nan],
        ),
        ([5, 7, 9], [0, 2, 4]),
    ],
    ids=["text", "compact", "unix", "milliseconds", "utc", "plain"],
)
def test_times_are_read_in_days(times, days):
    found, dated = _log.to_days(pd.Series(times))
    np.testing.assert_allclose(found - found[0], days, atol=1e-6)
    assert dated == (times[0] != 5)
    if dated:
        assert found[0] == pytest.approx(20_484)


def test_rows_are_put_in_order_of_time():
    log, _, _, _ = _load(_table())
    assert list(log.items[log.item]) == ["b", "c", "a"]
    assert list(log.customers[log.customer]) == [2, 1, 1]


def test_blank_and_repeated_names():
    table = _table(
        customer=[1.0, np.nan, 1.0], item=[" a", "b", "a "], time=[1, 2, 3]
    )
    log, _, _, notes = _load(table)
    assert list(log.customers) == [1] and list(log.items) == ["a"]
    assert len(log) == 2 and "Left out 1 row" in notes[0]


def test_ratings_and_quantities_change_the_worth():
    rated = _load(_table(rating=[5, 1, 3], time=[1, 2, 3]))[0]
    assert rated.value[0] > 0 == rated.value[1]
    assert list(rated.goal) == [True, False, False]
    sold = _load(_table(quantity=[1, 8, -2], time=[1, 2, 3]))[0]
    # A return isn't a choice, so its row is left out.
    assert len(sold) == 2 and sold.goal.all()
    assert sold.value[1] > sold.value[0] > 0


def test_actions_get_their_usual_or_given_worth():
    action = pd.Series(["View", "add_to_cart", "Käufe"], dtype="category")
    table = _table(action=action, time=[1, 2, 3])
    log, _, _, notes = _load(table)
    worth = dict(zip(log.actions, log.worth))
    assert worth == {"View": 1, "add_to_cart": 5, "Käufe": 1}
    assert notes == ["Counted Käufe with a weight of 1"]
    log = _load(table, weights={"käufe": 9, "view": 0})[0]
    assert dict(zip(log.actions, log.worth))["Käufe"] == 9
    assert log.value[0] == 0
    log = _load(table, goal="add to cart")[0]
    assert list(log.goal) == [False, True, False]


def test_goal_is_the_best_action_with_enough_events():
    codes = np.repeat([0, 1, 2], [500, 150, 20])
    names, worth = ("view", "cart", "buy"), np.array([1.0, 5.0, 10.0])
    assert list(_worth.goals(names, codes, worth, None)) == [False, True, False]
    assert list(_worth.goals(names, codes, worth, "buy")) == [False] * 2 + [
        True
    ]


def test_every_usual_word_is_known_once():
    lists = _worth._WORTH  # pylint: disable=protected-access
    words = [word for text in lists.values() for word in text.split()]
    assert len(words) == len(set(words))
    assert all(word == _worth.plain(word) for word in words)


def test_item_table_joins_by_name_in_any_order():
    items = pd.DataFrame(
        {"item": ["d", "b", "b", None], "price": [4.0, 2.0, 9.0, 1.0]}
    )
    log, about, _, _ = _load(_table(), items)
    assert set(log.items) == {"a", "b", "c", "d"}
    prices = dict(zip(log.items, about["price"]))
    assert prices["b"] == 2 and prices["d"] == 4
    assert np.isnan(prices["a"]) and np.isnan(prices["c"])
    text = pd.DataFrame({"sku": ["1", "2"], "price": [1, 2]})
    log, about, _, _ = _load(_table(item=[1, 2, 3]), text)
    assert dict(zip(log.items, about["price"]))[2] == 2


def test_wrong_item_tables_say_what_is_missing():
    with pytest.raises(ValueError, match="needs the column 'item'"):
        _load(_table(), pd.DataFrame({"price": [1]}))
    with pytest.raises(ValueError, match="such as 'b', the table 'x'"):
        _load(_table(), pd.DataFrame({"item": ["x"], "price": [1]}))


def test_wrong_weights_and_goals():
    table = _table(action=["view", "view", "buy"])
    with pytest.raises(ValueError, match="weights name actions that never"):
        _load(table, weights={"rent": 3})
    with pytest.raises(ValueError, match="isn't one of"):
        _load(table, goal="rent")
    with pytest.raises(ValueError, match="weight above zero"):
        _load(table, weights={"view": -1, "buy": 0})


def test_goal_decides_what_the_learned_lists_aim_for():
    rng = np.random.default_rng(0)
    count = 12_000
    item = rng.integers(0, 40, count)
    # Items below 20 get many clicks, the others get the sales.
    sale = rng.random(count) < np.where(item < 20, 0.02, 0.3)
    kept = (item < 20) | (rng.random(count) < 0.4)
    events = pd.DataFrame(
        {
            "customer": rng.integers(0, 1_500, count),
            "item": item,
            "time": np.arange(count),
            "action": np.where(sale, "buy", "click"),
        }
    )[kept]
    model = recommend.Recommender().fit(events, ["worth", "learned"])
    assert model.leaderboard()["model"].iat[0] == "learned"
    assert (model.recommend(range(50), count=5)["item"] >= 20).mean() > 0.9
    # With clicks as the goal the other half comes first.
    model = recommend.Recommender(goal="click").fit(events, ["learned"])
    assert (model.recommend(range(50), count=5)["item"] < 20).mean() > 0.9
