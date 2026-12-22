# SPDX-License-Identifier: SUL-1.0
"""Tests recommendations on planted tastes and in the cases users hit."""

import re

import numpy as np
import pandas as pd
import pytest

from falak_ml import recommend
from falak_ml.forecast._input_leaks import LeakageWarning


def _events(count=6_000, seed=0) -> pd.DataFrame:
    """Gives each of four groups of customers its own 25 products."""
    rng = np.random.default_rng(seed)
    customer = rng.integers(0, 300, count)
    own = customer % 4 * 25 + rng.integers(0, 25, count)
    item = np.where(rng.random(count) < 0.9, own, rng.integers(0, 100, count))
    days = pd.to_timedelta(rng.random(count) * 90, unit="D")
    return pd.DataFrame(
        {
            "customer": customer,
            "item": [f"p{number}" for number in item],
            "time": pd.Timestamp("2026-01-01") + days,
        }
    )


def _group(items: pd.Series) -> np.ndarray:
    return items.str[1:].astype(int).to_numpy() // 25


@pytest.fixture(name="fitted", scope="module")
def _fitted():
    return recommend.Recommender().fit(_events())


def test_finds_the_planted_taste(fitted):
    lists = fitted.recommend(count=5)
    right = _group(lists["item"]) == lists["customer"].to_numpy() % 4
    assert right.mean() > 0.95
    board = fitted.leaderboard().set_index("model")
    assert board["ndcg"].idxmax() != "popular"
    assert board["ndcg"].max() > 3 * board.loc["popular", "ndcg"]


def test_lists_are_full_ranked_and_without_bought_items(fitted):
    events = _events()
    lists = fitted.recommend(count=7)
    assert lists.groupby("customer").size().eq(7).all()
    assert (
        lists.groupby("customer")["rank"]
        .apply(list)
        .map(lambda ranks: ranks == list(range(1, 8)))
        .all()
    )
    assert not lists.duplicated(["customer", "item"]).any()
    bought = set(zip(events["customer"], events["item"]))
    assert not bought & set(zip(lists["customer"], lists["item"]))


def test_repeat_shows_bought_items():
    events = _events()
    model = recommend.Recommender(repeat=True).fit(events, ["again"])
    assert model.leaderboard()["model"].iat[0] == "again"
    first = model.recommend(5, count=3)
    past = set(events.loc[events["customer"] == 5, "item"])
    assert set(first["item"]) <= past
    assert set(first["reason"]) == {"Chosen before"}


def test_lists_follow_customers_who_buy_the_same_again():
    """Food is shown again, films are not, and the report says which."""
    rng = np.random.default_rng(0)
    customer = rng.integers(0, 60, 3000)
    food = pd.DataFrame(
        {
            "customer": customer,
            "item": customer % 12 * 5 + rng.integers(0, 5, 3000),
            "time": pd.date_range("2025-01-01", periods=3000, freq="h"),
        }
    )
    model = recommend.Recommender().fit(food, ["again"])
    lists = model.recommend(count=3)
    bought = set(zip(food["customer"], food["item"]))
    assert set(zip(lists["customer"], lists["item"])) <= bought
    assert "may show what a customer already chose" in model.report()
    films = food.drop_duplicates(["customer", "item"])
    fresh = recommend.Recommender().fit(films, ["popular"])
    lists = fresh.recommend(count=3)
    assert not bought & set(zip(lists["customer"], lists["item"]))
    assert "already chose" not in fresh.report()


def test_reasons_name_a_past_choice(fitted):
    events = _events()
    lists = fitted.recommend([5, 6], count=5)
    for row in lists.itertuples():
        past = events.loc[events["customer"] == row.customer, "item"]
        named = re.fullmatch(
            r"People who chose (\S+) also chose this", row.reason
        )
        assert named and named[1] in set(past)


def test_new_customers_get_what_is_popular_lately():
    events = _events()
    late = events["time"] > events["time"].quantile(0.96)
    events.loc[late & (np.arange(len(events)) % 2 == 0), "item"] = "p7"
    model = recommend.Recommender().fit(events, ["similar"])
    lists = model.recommend(["new", 5], 3)
    assert list(lists["customer"]) == ["new"] * 3 + [5] * 3
    assert lists["item"].iat[0] == "p7"
    assert lists["reason"].iat[0] == "Popular lately"


def test_says_plainly_when_nothing_beats_popular():
    rng = np.random.default_rng(1)
    events = pd.DataFrame(
        {
            "customer": rng.integers(0, 500, 3_000),
            "item": np.minimum(rng.geometric(0.1, 3_000), 60),
            "time": np.arange(3_000),
        }
    )
    model = recommend.Recommender().fit(events, ["similar"])
    assert model.leaderboard()["model"].iat[0] == "popular"
    assert "No method beat" in model.report()


def test_similar_items_come_from_the_same_group(fitted):
    found = fitted.similar("p30", count=8)
    assert (_group(found["item"]) == 1).all()
    assert "p30" not in set(found["item"])
    assert found["similarity"].is_monotonic_decreasing
    with pytest.raises(ValueError, match="have the item"):
        fitted.similar("nothing")


def test_order_of_rows_and_the_callers_table_do_not_matter(fitted):
    events = _events()
    shuffled = events.sample(frac=1, random_state=3)
    before = shuffled.copy()
    model = recommend.Recommender().fit(shuffled)
    pd.testing.assert_frame_equal(shuffled, before)
    scores = ["model", "ndcg", "recall"]
    pd.testing.assert_frame_equal(
        model.leaderboard()[scores], fitted.leaderboard()[scores]
    )


def test_own_function_sees_only_earlier_events():
    events, seen = _events(), []

    def mine(known, customers, count):
        seen.append(known["time"].max())
        return pd.DataFrame(
            {"customer": np.repeat(customers, 1), "item": "p1"}
        ).head(len(customers) * count)

    model = recommend.Recommender().fit(events, {"mine": mine})
    assert set(model.leaderboard()["model"]) == {"popular", "mine"}
    limit = events["time"].quantile(0.8)
    assert seen[0] <= limit + pd.Timedelta(1, "h")


def test_own_model_that_knows_the_answer_wins_with_a_warning():
    events = _events()

    class Oracle:
        """Shows each customer what they choose later."""

        def fit(self, known):
            del known
            return self

        def recommend(self, customers, count):
            """Lists the latest choices first."""
            table = events[events["customer"].isin(customers)]
            table = table.sort_values("time", ascending=False)
            table = table.drop_duplicates(["customer", "item"])
            return table.groupby("customer").head(count)

    with pytest.warns(LeakageWarning, match="oracle listed nearly"):
        model = recommend.Recommender().fit(events, {"oracle": Oracle()})
    assert model.leaderboard()["model"].iat[0] == "oracle"
    assert model.leaderboard()["ndcg"].iat[0] > 0.95


class _Latest:
    """Shows the items of the latest events it learned from."""

    latest = None

    def fit(self, known):
        """Remembers what came last."""
        self.latest = known["item"].iloc[::-1].drop_duplicates()

    def recommend(self, customers, count):
        """Shows everyone the same."""
        return pd.DataFrame(
            {
                "customer": np.repeat(customers, count),
                "item": np.tile(self.latest.iloc[:count], len(customers)),
            }
        )


def test_every_test_gets_a_fresh_copy_of_the_users_model():
    events, mine = _events(), _Latest()
    model = recommend.Recommender(repeat=True).fit(events, {"mine": mine})
    assert mine.latest is None
    twice = recommend.compare({"one": mine, "two": mine}, events=events)
    board = twice.leaderboard().set_index("model")
    assert board.ndcg["one"] == board.ndcg["two"]
    assert "mine" in set(model.leaderboard()["model"])


def test_actions_decide_what_counts():
    events = _events().assign(action="viewed")
    events.loc[::5, "action"] = "bought"
    hated = events["item"] == "p0"
    events.loc[hated, "action"] = "hide"
    lists = recommend.Recommender().fit(events).recommend(count=10)
    # Viewed items may be shown again, bought ones may not.
    pairs = set(zip(lists["customer"], lists["item"]))
    bought = events[events["action"] == "bought"]
    viewed = events[events["action"] == "viewed"]
    assert not pairs & set(zip(bought["customer"], bought["item"]))
    assert pairs & set(zip(viewed["customer"], viewed["item"]))
    assert "p0" not in set(lists.loc[lists["score"] > 0, "item"])


def test_gaps_and_spaces_are_cleaned():
    events = _events()
    events["customer"] = events["customer"].astype(float)
    events.loc[3, "customer"] = np.nan
    events.loc[4, "item"] = " p1 "
    events.loc[5, "item"] = None
    model = recommend.Recommender().fit(events)
    assert "Left out 2 rows" in model.report()
    assert set(model.recommend(5)["customer"]) == {5}
    assert " p1 " not in set(model.recommend()["item"])


def test_saved_recommender_gives_the_same_lists(fitted, tmp_path):
    path = tmp_path / "shop.falak"
    fitted.save(path)
    with pytest.raises(ValueError, match="trusted"):
        recommend.Recommender.load(path)
    opened = recommend.Recommender.load(path, trusted=True)
    pd.testing.assert_frame_equal(
        opened.recommend([1, 2, "new"]), fitted.recommend([1, 2, "new"])
    )


@pytest.mark.parametrize(
    ("change", "options", "message"),
    [
        ({"columns": ["a", "b", "time"]}, {}, "Pass customer="),
        ({}, {"customer": "who"}, "Missing columns: \\['who'\\]"),
        ({}, {"goal": "bought"}, "need a column of actions"),
    ],
)
def test_wrong_input_says_what_to_do(change, options, message):
    events = _events(200).set_axis(
        change.get("columns", ["customer", "item", "time"]), axis=1
    )
    with pytest.raises(ValueError, match=message):
        recommend.Recommender(**options).fit(events)


def test_other_wrong_calls():
    with pytest.raises(ValueError, match="Call fit first"):
        recommend.Recommender().recommend()
    with pytest.raises(ValueError, match="Pick from"):
        recommend.Recommender().fit(_events(200), ["magic"])
    with pytest.raises(ValueError, match="two different times"):
        recommend.Recommender().fit(_events(200).assign(time=1))
    with pytest.raises(ValueError, match="no rows"):
        recommend.Recommender().fit(_events(200).iloc[:0])


def test_catalog_lists_every_method():
    table = recommend.models()
    assert {"popular", "similar", "sar", "ease"} <= set(table["name"])
    assert table["default"].any() and not table["default"].all()


@pytest.mark.parametrize("repeat", [False, True])
@pytest.mark.parametrize(
    "change",
    [
        {"time": np.repeat([1, 2], 60)},
        {"item": [f"i{n}" if n % 2 else n for n in np.arange(120) * 7 % 30]},
        {"customer": np.arange(120) % 2 == 0, "item": np.arange(120)},
        {"rating": np.arange(120) % 5},
        {"action": np.where(np.arange(120) % 9, "view", "buy")},
    ],
    ids=["two times", "mixed names", "two customers", "ratings", "actions"],
)
def test_small_and_odd_tables_work(change, repeat):
    number = np.arange(120)
    table = pd.DataFrame(
        {
            "customer": number * 11 % 17,
            "item": number * 7 % 30,
            "time": number,
        }
    ).assign(**change)
    model = recommend.Recommender(repeat=repeat).fit(table, count=3)
    lists = model.recommend(count=3)
    assert not lists.duplicated(["customer", "item"]).any()
    assert len(model.recommend(["new"], 3)) == 3
    assert model.recommend([]).empty
    recommend.Pipeline().fit(table).recommend(count=3)


def test_a_pipeline_learns_from_one_customer():
    table = pd.DataFrame(
        {"customer": 1, "item": np.arange(90) % 9, "time": np.arange(90)}
    )
    lists = recommend.Pipeline(filters=[]).fit(table).recommend(count=3)
    assert len(lists) == 3
