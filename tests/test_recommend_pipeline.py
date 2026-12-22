# SPDX-License-Identifier: SUL-1.0
"""Tests the four steps of an algorithm against slow loops over its lists."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import recommend

_CUSTOMERS, _ITEMS = 200, 60
_NOW = pd.Timestamp("2026-04-01")


def _shop(seed=0, count=6_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Makes a shop where each customer prefers one of three brands."""
    rng = np.random.default_rng(seed)
    customer = rng.integers(0, _CUSTOMERS, count)
    own = customer % 3 + 3 * rng.integers(0, _ITEMS // 3, count)
    item = np.where(
        rng.random(count) < 0.8, own, rng.integers(0, _ITEMS, count)
    )
    action = rng.choice(["view", "buy", "hide"], count, p=[0.7, 0.25, 0.05])
    events = pd.DataFrame(
        {
            "customer": customer,
            "item": item,
            "time": _NOW - pd.to_timedelta(rng.random(count) * 90, unit="D"),
            "action": action,
        }
    )
    number = np.arange(_ITEMS)
    items = pd.DataFrame(
        {
            "item": number,
            "brand": np.array(["ash", "birch", "cedar"])[number % 3],
            "maker": number // 4,
            "price": rng.permutation(number) + 5.0,
            "stock": np.where(number % 7 == 0, 0, number),
            "out": _NOW - pd.to_timedelta(number * 2 + 1, unit="D"),
        }
    )
    return events, items


@pytest.fixture(name="shop", scope="module")
def _shop_fixture():
    return _shop()


def _fit(shop, *steps, **options):
    events, items = shop
    options.setdefault("candidates", ["alike", "similar"])
    options.setdefault("score", "order")
    return recommend.Pipeline(*steps, **options).fit(events, items=items)


def _pairs(events, chosen) -> set:
    rows = events[chosen]
    return set(zip(rows["customer"], rows["item"]))


def _slow_filters(events, items) -> dict[str, tuple]:
    """Says for each filter which pairs it has to leave out."""
    table = items.set_index("item")
    hidden = _pairs(events, events["action"] == "hide")
    brands = {(who, table["maker"][item]) for who, item in hidden}
    bought = _pairs(events, events["action"] == "buy")
    seen = _pairs(events, events["action"] != "")
    newest = events["time"].max() - pd.Timedelta(days=30)
    return {
        "already bought": (
            recommend.Bought(),
            lambda who, item: (who, item) in bought,
        ),
        "already seen": (
            recommend.Seen(),
            lambda who, item: (who, item) in seen,
        ),
        "turned down before": (
            recommend.Disliked(),
            lambda who, item: (who, item) in hidden,
        ),
        "turned down": (
            recommend.Disliked("maker"),
            lambda who, item: (who, table["maker"][item]) in brands,
        ),
        "out of stock": (
            recommend.InStock("stock"),
            lambda who, item: table["stock"][item] == 0,
        ),
        "not from the last 30 days": (
            recommend.Fresh("out", 30),
            lambda who, item: not (
                newest <= table["out"][item] <= events["time"].max()
            ),
        ),
        "cheap enough": (
            _cheap_enough,
            lambda who, item: table["price"][item] >= 30,
        ),
    }


def _cheap_enough(table):
    return table["price"] < 30


@pytest.mark.parametrize("name", _slow_filters(*_shop()))
def test_filters_leave_out_exactly_what_they_say(shop, name):
    step, banned = _slow_filters(*shop)[name]
    model = _fit(shop, filters=[step])
    lists = model.recommend(count=8)
    for who, group in lists.groupby("customer"):
        assert not any(banned(who, item) for item in group["item"])
        allowed = sum(not banned(who, item) for item in range(_ITEMS))
        assert len(group) == min(8, allowed)
    story = model.explain(4)
    left_out = story["note"].str.startswith("left out")
    assert left_out.any()
    assert left_out.tolist() == [banned(4, item) for item in story["item"]]


def test_first_filter_that_applies_gives_the_reason(shop):
    events, _ = shop
    model = _fit(shop, filters=[recommend.Bought(), recommend.Seen()])
    story = model.explain(4).set_index("item")["note"]
    bought = _pairs(events, events["action"] == "buy")
    for item in story.index[story == "left out: already seen"]:
        assert (4, item) not in bought
    for item in story.index[story == "left out: already bought"]:
        assert (4, item) in bought


def _slow_limit(rows, table, most=2):
    counts, kept = {}, []
    for item, score in rows:
        brand = table["brand"][item]
        counts[brand] = counts.get(brand, 0) + 1
        if counts[brand] <= most:
            kept.append((item, score))
    return kept


def _slow_variety(rows, table, fade=0.5):
    counts, lowered = {}, []
    for item, score in rows:
        brand = table["brand"][item]
        lowered.append((item, score * fade ** counts.get(brand, 0)))
        counts[brand] = counts.get(brand, 0) + 1
    return sorted(lowered, key=lambda row: -row[1])


def _slow_pin(rows, table, items=(50, 3), place=3):
    del table
    rest = [row for row in rows if row[0] not in items]
    scores = dict(rows)
    pinned = [(item, scores[item]) for item in items if item in scores]
    return rest[: place - 1] + pinned + rest[place - 1 :]


def _slow_cheapest(rows, table):
    return sorted(rows, key=lambda row: table["price"][row[0]])


def _cheapest_first(table):
    return table.sort_values("price")


@pytest.mark.parametrize(
    ("rule", "slow"),
    [
        (recommend.Limit("brand", 2), _slow_limit),
        (recommend.Variety("brand", 0.5), _slow_variety),
        (recommend.Pin([50, 3], place=3), _slow_pin),
        (_cheapest_first, _slow_cheapest),
    ],
    ids=["limit", "variety", "pin", "function"],
)
def test_rules_match_a_loop_over_the_full_list(shop, rule, slow):
    table = shop[1].set_index("item")
    plain = _fit(shop).recommend(count=_ITEMS)
    ruled = _fit(shop, rules=[rule]).recommend(count=_ITEMS)
    for who, group in plain.groupby("customer"):
        wanted = slow(list(zip(group["item"], group["score"])), table)
        found = ruled[ruled["customer"] == who]
        assert list(found["item"]) == [item for item, _ in wanted]
        np.testing.assert_allclose(
            found["score"], [score for _, score in wanted]
        )


def test_limits_still_fill_the_lists(shop):
    lists = _fit(shop, rules=[recommend.Limit("maker", 1)]).recommend(count=10)
    assert lists.groupby("customer").size().eq(10).all()
    makers = lists.assign(maker=lists["item"] // 4)
    assert not makers.duplicated(["customer", "maker"]).any()


def test_rules_apply_one_after_the_other(shop):
    rules = [recommend.Variety("brand"), recommend.Pin(7)]
    model = _fit(shop, rules=rules)
    lists = model.recommend(["new", *range(20)], count=5)
    events, _ = shop
    bought = _pairs(events, events["action"] == "buy")
    first = lists[lists["rank"] == 1].set_index("customer")["item"]
    for who, item in first.items():
        assert (item == 7) == ((who, 7) not in bought)
    who = first.index[(first == 7) & (first.index != "new")][0]
    story = model.explain(who).set_index("item")["note"]
    assert "moved up: pinned items" in story[7]
    assert story.str.contains("variety in brand").any()


def test_score_adds_chances_times_worth(shop):
    worth = {"view": 1, "buy": 10, "hide": -20}
    story = _fit(shop, score=worth).explain(5)
    kept = story[story["score"].notna()]
    total = sum(
        value * kept[f"chance of {name}"] for name, value in worth.items()
    )
    np.testing.assert_allclose(kept["score"], total)
    assert kept["score"].is_monotonic_decreasing


def _bait() -> pd.DataFrame:
    """Makes a feed where items 0 to 4 are opened most, then hidden."""
    rng = np.random.default_rng(5)
    count = 20_000
    item = rng.integers(0, 40, count)
    bait = item < 5
    kept = bait | (rng.random(count) < 0.2)
    action = np.where(bait & (rng.random(count) < 0.6), "hide", "open")
    return pd.DataFrame(
        {
            "customer": rng.integers(0, 2_000, count),
            "item": item,
            "time": np.arange(count),
            "action": action,
        }
    )[kept]


def test_worth_below_zero_pushes_bait_down():
    events = _bait()
    shown = {}
    for name, score in {
        "opens": {"open": 1},
        "both": {"open": 1, "hide": -5},
    }.items():
        model = recommend.Pipeline("popular", filters=[], score=score)
        lists = model.fit(events).recommend(["new"], count=5)
        shown[name] = set(lists["item"])
    # The chances are estimates, so one place can go to another item.
    assert len(shown["opens"] & set(range(5))) >= 3
    assert not shown["both"] & set(range(5))


def test_score_can_be_a_function(shop):
    model = _fit(shop, score=lambda table: -table["price"])
    story = model.explain(3)
    price = shop[1].set_index("item")["price"]
    kept = story[story["rank"].notna()]
    assert list(kept["score"]) == [-price[item] for item in kept["item"]]
    assert kept["score"].is_monotonic_decreasing


class _Loyal:
    """A user's model that always shows the customer's own number."""

    def fit(self, events):
        """Needs nothing."""
        assert set(events) >= {"customer", "item", "time", "action"}

    def recommend(self, customers, count):
        """Shows one item."""
        del count
        return pd.DataFrame(
            {"customer": customers, "item": np.asarray(customers) % _ITEMS}
        )


def _latest(events, customers, count):
    rows = events[events["customer"].isin(customers)]
    return rows.iloc[::-1].groupby("customer").head(count)


def test_candidates_can_be_lists_functions_and_models(shop):
    model = _fit(
        shop,
        candidates={
            "sale": [11, 12],
            "latest": _latest,
            "loyal": _Loyal(),
            "brands": recommend.Favorites("brand"),
        },
        filters=[],
        fill=False,
    )
    story = model.explain(5, count=30).set_index("item")["suggested_by"]
    assert "sale" in story[11] and "sale" in story[12]
    assert "loyal" in story[5]
    events, items = shop
    mine = events[events["customer"] == 5]
    for item in mine["item"]:
        assert "latest" in story[item]
    share = mine.merge(items, on="item").groupby("brand").size()
    favorite = share.idxmax()
    brands = items.set_index("item")["brand"]
    suggested = story[story.str.contains("brands")].index
    assert (brands[suggested[:5]] == favorite).all()


def test_new_items_come_from_the_item_table(shop):
    events, items = shop
    fresh = pd.DataFrame(
        {
            "item": [900, 901, 902],
            "brand": ["ash", "birch", "ash"],
            "out": [
                events["time"].max() - pd.Timedelta(hours=1),
                events["time"].max() - pd.Timedelta(days=50),
                events["time"].max() + pd.Timedelta(days=1),
            ],
        }
    )
    more = pd.concat([items, fresh], ignore_index=True)
    model = recommend.Pipeline(
        {
            "brands": recommend.Favorites("brand", out="out"),
            "newest": recommend.Newest("out"),
        },
        score="order",
    ).fit(events, items=more)
    lists = model.recommend(range(60), count=20)
    who = lists.loc[lists["item"] == 900, "customer"]
    assert len(who) >= 5 and (who % 3 == 0).mean() > 0.8
    new = model.recommend("new", count=5)
    assert new["item"].iat[0] == 900 and new["reason"].iat[0] == "New"
    assert 902 not in set(lists["item"]) | set(new["item"])


def test_lists_stay_short_without_fillers(shop):
    model = _fit(shop, candidates=[[11, 12]], filters=[], fill=False)
    assert model.recommend("new")["item"].tolist() == [11, 12]
    assert _fit(shop, candidates="alike", fill=False).recommend("new").empty


def test_explain_agrees_with_the_list(shop):
    model = _fit(shop, score=None, rules=[recommend.Limit("brand", 3)])
    lists, story = model.recommend(8, count=6), model.explain(8, count=6)
    shown = story[story["rank"].notna()]
    assert list(shown["item"]) == list(lists["item"])
    assert list(shown["rank"]) == list(range(1, 7))
    rest = story[story["rank"].isna()]
    assert rest["note"].ne("").all()
    assert rest["note"].str.contains("left out: at most 3 per brand").any()
    assert story["suggested_by"].ne("").all()


def test_compare_ranks_own_algorithms_with_the_default(shop):
    events, items = shop
    good = recommend.Pipeline(["alike", "ease"], score="order")
    bad = recommend.Pipeline([[1, 2, 3]], score="order", fill=False)
    result = recommend.compare(
        {"good": good, "bad": bad}, "default", events=events, items=items
    )
    board = result.leaderboard()
    assert set(board["model"]) == {"good", "bad", "default", "popular"}
    assert board["model"].iat[-1] == "bad"
    assert "Falak's default" in result.report() or (
        board["model"].iat[0] == "default"
    )
    alone = recommend.compare(good, events=events, items=items)
    kept = ["ndcg", "recall", "coverage"]
    pd.testing.assert_frame_equal(
        alone.leaderboard().set_index("model").loc[["algorithm 1"], kept],
        board.set_index("model")
        .loc[["good"], kept]
        .rename({"good": "algorithm 1"}),
    )


def test_tests_ignore_todays_stock(shop):
    events, items = shop
    without = items.assign(stock=0)
    plain = recommend.Pipeline("alike", score="order")
    stocked = recommend.Pipeline(
        "alike",
        filters=[recommend.Bought(), recommend.InStock("stock")],
        score="order",
    )
    result = recommend.compare(
        {"plain": plain, "stocked": stocked}, events=events, items=without
    )
    board = result.leaderboard().set_index("model")
    assert board.ndcg["plain"] == board.ndcg["stocked"]
    assert stocked.fit(events, items=without).recommend().empty


def test_saved_pipeline_gives_the_same_lists(shop, tmp_path):
    model = _fit(
        shop,
        filters=[recommend.Bought(), lambda table: table["price"] > 9],
        score=None,
    )
    model.save(tmp_path / "own.falak")
    opened = recommend.Pipeline.load(tmp_path / "own.falak", trusted=True)
    pd.testing.assert_frame_equal(opened.recommend(), model.recommend())
    with pytest.raises(ValueError, match="Expected a saved Recommender"):
        recommend.Recommender.load(tmp_path / "own.falak", trusted=True)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"candidates": []}, "at least one source"),
        ({"candidates": ["magic"]}, "Unknown method: magic. Pick from"),
        ({"candidates": {"odd": 5}}, "odd must be a list of items"),
        ({"candidates": {"sale": [999]}}, "have the item 999"),
        ({"filters": [recommend.Bought]}, "isn't a filter"),
        ({"filters": [lambda table: 1]}, "own rule must return true or"),
        ({"filters": [recommend.InStock("left")]}, "no column 'left'"),
        ({"rules": ["brand"]}, "isn't a rule"),
        ({"rules": [lambda table: None]}, "own rule must return rows"),
        ({"score": {}}, "at least one action"),
        ({"score": {"rent": 1}}, "actions that never occur"),
        ({"score": "best"}, "score must be the worth"),
        ({"score": lambda table: 1}, "one number for each row"),
        ({"columns": {"who": "customer"}}, r"columns names \['who'\]"),
    ],
)
def test_wrong_steps_say_what_to_do(shop, options, message):
    with pytest.raises(ValueError, match=message):
        _fit(shop, **options)


def test_wrong_limits_are_refused_at_once():
    with pytest.raises(ValueError, match="most must be"):
        recommend.Limit("brand", 0)
    with pytest.raises(ValueError, match="fade must be"):
        recommend.Variety("brand", 1.0)
    with pytest.raises(ValueError, match="counts from 1"):
        recommend.Pin(5, place=0)
