# SPDX-License-Identifier: SUL-1.0
"""Tests order plans against closed forms and brute-force simulation."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast

_TODAY = pd.Timestamp("2025-03-03")


def _paths(draws, names=None):
    """Turns demand per item, sample and day into a table of paths."""
    items, count, days = draws.shape
    names = names or [f"i{index}" for index in range(items)]
    index = pd.MultiIndex.from_product(
        [names, range(count), pd.date_range(_TODAY, periods=days)],
        names=["unique_id", "sample", "ds"],
    )
    return pd.DataFrame({"prediction": draws.ravel()}, index).reset_index()


def _play(draws, stock, incoming, arrive, until, quantity):
    """Sells day by day on one item, the slow and obvious way.

    Returns the units missing between both deliveries, the units left at the
    end, and whether the shelf was empty before the order came, per path.
    """
    missing, left, early = [], [], []
    for path in draws:
        shelf, lost, before = stock, 0.0, False
        for day, asked in enumerate(path[:until]):
            shelf += incoming[day] + (quantity if day == arrive else 0)
            gap = max(asked - shelf, 0)
            shelf = max(shelf - asked, 0)
            if day >= arrive:
                lost += gap
            elif gap > 0:
                before = True
        missing.append(lost)
        left.append(shelf)
        early.append(before)
    return np.mean(missing), np.mean(left), np.mean(early)


def test_newsvendor_closed_form():
    # Each day has a mean of 100 and a deviation of 20, over 2 + 3 days.
    rng = np.random.default_rng(0)
    draws = rng.normal(100, 20, (1, 20000, 5))
    plan = forecast.order_plan(
        _paths(draws),
        350,
        lead_time=2,
        review_every=3,
        shortage_cost=9,
        surplus_cost=1,
    )
    expected = 500 + stats.norm.ppf(0.9) * 20 * np.sqrt(5) - 350
    assert plan.table["quantity"].item() == pytest.approx(expected, abs=1.5)
    assert plan.table["chance_out_after"].item() == pytest.approx(0.1, abs=0.01)


def test_days_that_move_together_need_more_stock():
    rng = np.random.default_rng(1)
    alone = rng.normal(100, 20, (1, 20000, 4))
    together = np.repeat(rng.normal(100, 20, (1, 20000, 1)), 4, axis=2)
    settings = dict(lead_time=0, review_every=4, service_level=0.9)
    sizes = [
        forecast.order_plan(_paths(draws), 0, **settings).table["quantity"][0]
        for draws in (alone, together)
    ]
    # The spread of a sum grows with the root of 4 days, or with all 4.
    extra = stats.norm.ppf(0.9) * 20 * np.array([2, 4])
    np.testing.assert_allclose(sizes, 400 + extra, atol=3)


@pytest.mark.parametrize("seed", range(6))
def test_brute_force_finds_no_cheaper_order(seed):
    rng = np.random.default_rng(seed)
    draws = rng.poisson(rng.uniform(1, 6), (1, 60, 7)).astype(float)
    stock, lead, review = rng.integers(0, 12), int(rng.integers(0, 4)), 3
    incoming = np.zeros(7)
    day = int(rng.integers(0, 6))
    incoming[day] = rng.integers(0, 8)
    shortage, surplus = 4.0, 1.0
    plan = forecast.order_plan(
        _paths(draws),
        float(stock),
        lead_time=lead,
        review_every=review,
        on_order=pd.DataFrame(
            {
                "ds": [_TODAY + pd.Timedelta(day, "D")],
                "quantity": [incoming[day]],
            }
        ),
        shortage_cost=shortage,
        surplus_cost=surplus,
    ).table.iloc[0]

    def play(quantity):
        return _play(draws[0], stock, incoming, lead, lead + review, quantity)

    costs = [
        shortage * lost + surplus * left
        for lost, left, _ in map(play, range(60))
    ]
    assert costs[plan["quantity"]] == pytest.approx(min(costs), abs=1e-9)
    assert plan["chance_out_before"] == pytest.approx(play(0)[2])


def test_budget_is_shared_as_well_as_brute_force_can():
    rng = np.random.default_rng(3)
    draws = np.stack([rng.poisson(mean, (80, 3)) for mean in (2, 3, 4)])
    price = np.array([1.0, 2.0, 1.5])
    shortage = np.array([3.0, 8.0, 5.0])
    plan = forecast.order_plan(
        _paths(draws.astype(float)),
        pd.DataFrame(
            {
                "unique_id": ["i0", "i1", "i2"],
                "on_hand": 0,
                "unit_cost": price,
                "shortage_cost": shortage,
                "surplus_cost": 1.0,
            }
        ),
        lead_time=0,
        review_every=3,
        budget=25,
    )
    need = draws.sum(axis=2)

    def cost(quantity):
        gap = need - np.asarray(quantity)[:, None]
        each = shortage * np.maximum(gap, 0).mean(axis=1)
        return (each + np.maximum(-gap, 0).mean(axis=1)).sum()

    found = plan.table.set_index("unique_id").loc[["i0", "i1", "i2"]]
    chosen = found["quantity"].to_numpy()
    options = [
        option
        for option in itertools.product(range(26), range(13), range(17))
        if option @ price <= 25
    ]
    best = min(map(cost, options))
    assert 23 <= chosen @ price <= 25
    assert cost(chosen) <= best * 1.03
    assert set(found["limited_by"]) <= {"budget", ""}
    assert "The budget cut" in plan.report()


def _steady(**settings):
    """Plans one item that sells exactly ten a day."""
    draws = np.full((1, 20, 14), 10.0)
    options = dict(lead_time=2, review_every=5) | settings
    stock = options.pop("stock", 30)
    return forecast.order_plan(_paths(draws), stock, **options).table.iloc[0]


def test_packs_and_limits_with_certain_demand():
    # 70 units are needed in 7 days, and 30 are there.
    assert _steady()["quantity"] == 40
    assert _steady(pack_size=12)["quantity"] == 48
    assert _steady(minimum_order=55)["quantity"] == 55
    # 10 units are left after 2 days, so 25 fit below 35.
    held = _steady(maximum_stock=35)
    assert (held["quantity"], held["limited_by"]) == (25, "maximum stock")
    # Units that keep 3 days: 30 sell in time, and 10 are there already.
    fresh = _steady(shelf_life=3)
    assert (fresh["quantity"], fresh["limited_by"]) == (20, "shelf life")
    assert _steady(space=10, unit_size=0.5)["quantity"] == 20
    boxes = _steady(space=10, unit_size=0.5, pack_size=6)
    assert (boxes["quantity"], boxes["limited_by"]) == (18, "space")
    assert _steady(lead_time=4)["chance_out_before"] == 1


def test_dates_with_certain_demand():
    row = _steady(stock=125)
    assert not row["order_now"] and row["quantity"] == 0
    assert row["days_left"] == 12.5
    # An order in 5 days arrives on day 7 and one in 10 days on day 12, while
    # the shelf lasts for 12.5 days. The delivery after that comes on day 17.
    assert row["reorder_date"] == _TODAY + pd.Timedelta(10, "D")
    assert row["arrives"] == _TODAY + pd.Timedelta(2, "D")
    assert _steady()["reorder_date"] == _TODAY


def test_uncertain_lead_time_needs_more_stock():
    late = _steady(lead_time=[2, 2, 2, 6], service_level=0.9)
    assert late["quantity"] > _steady(service_level=0.9)["quantity"]
    assert late["chance_out_before"] == pytest.approx(0.25)


def test_lead_times_from_past_deliveries():
    past = pd.DataFrame(
        {
            "ordered": ["2025-01-01"] * 5,
            "received": ["2025-01-05"] * 5,
        }
    )
    pd.testing.assert_series_equal(
        _steady(lead_time=past), _steady(lead_time=4)
    )


def test_the_order_of_rows_and_the_inputs_do_not_change():
    rng = np.random.default_rng(5)
    paths = _paths(rng.poisson(5, (4, 50, 6)).astype(float))
    stock = pd.DataFrame(
        {"unique_id": ["i3", "i1", "i0", "i2"], "on_hand": [3, 40, 0, 20]}
    )
    kept = stock.copy(), paths.copy()
    settings = dict(lead_time=1, review_every=4)
    plan = forecast.order_plan(paths, stock, **settings)
    mixed = forecast.order_plan(
        paths.sample(frac=1, random_state=0), stock[::-1], **settings
    )
    pd.testing.assert_frame_equal(plan.table, mixed.table)
    pd.testing.assert_frame_equal(stock, kept[0])
    pd.testing.assert_frame_equal(paths, kept[1])
    assert plan.table["unique_id"][0] == "i0"


def test_wrong_inputs_are_explained():
    paths = _paths(np.full((2, 10, 6), 5.0))
    stock = {"i0": 1, "i1": 1}
    plan = forecast.order_plan
    with pytest.raises(ValueError, match="Forecast at least 9 periods"):
        plan(paths, stock, lead_time=2)
    with pytest.raises(ValueError, match="No stock given for i1. Use 0"):
        plan(paths, {"i0": 1}, lead_time=1, review_every=2)
    with pytest.raises(ValueError, match="Pass lead_time, or add a column"):
        plan(paths, stock, review_every=2)
    with pytest.raises(ValueError, match="service level or costs, not both"):
        plan(paths, stock, lead_time=1, service_level=0.9, shortage_cost=2)
    table = pd.DataFrame(
        {"unique_id": ["i0", "i1"], "on_hand": 1, "service_level": 0.9}
    )
    with pytest.raises(ValueError, match="service level or costs, not both"):
        plan(paths, table, lead_time=1, shortage_cost=2, surplus_cost=1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        plan(paths, stock, lead_time=1, review_every=2, service_level=95)
    with pytest.raises(ValueError, match="Pass unit_cost"):
        plan(paths, stock, lead_time=1, review_every=2, budget=10)
    with pytest.raises(ValueError, match="cannot be added up"):
        plan(paths.drop(columns="sample"), stock, lead_time=1)


def test_report_names_what_was_assumed():
    paths = _paths(np.full((1, 10, 6), 5.0))
    settings = dict(lead_time=1, review_every=2)
    text = forecast.order_plan(paths, {"i0": 1, "x": 2}, **settings).report()
    assert "1 item in the stock table has no forecast: x." in text
    assert "last in 95% of all cases" in text
    stock = {"i0": 1, "x": 2, "z": 3}
    text = forecast.order_plan(paths, stock, **settings).report()
    assert "2 items in the stock table have no forecast: x, z." in text


def test_item_without_demand_beside_one_that_expires():
    draws = np.stack([np.zeros((20, 14)), np.full((20, 14), 10.0)])
    stock = pd.DataFrame(
        {
            "unique_id": ["i0", "i1"],
            "on_hand": 0,
            "shelf_life": [np.inf, 3],
        }
    )
    plan = forecast.order_plan(
        _paths(draws), stock, lead_time=2, review_every=5
    )
    quantity = plan.table.set_index("unique_id")["quantity"]
    assert quantity.to_dict() == {"i0": 0, "i1": 30}


def _weekly_demand(items=12, days=330, seed=0):
    """Returns whole sales with a strong weekly pattern."""
    rng = np.random.default_rng(seed)
    day = np.arange(days)
    wave = 1 + 0.8 * np.sin(2 * np.pi * day / 7)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": f"i{index:02}",
                    "ds": pd.date_range("2024-01-01", periods=days),
                    "y": rng.poisson(level * wave),
                }
            )
            for index, level in enumerate(np.exp(rng.uniform(1, 3.5, items)))
        ],
        ignore_index=True,
    )


@pytest.fixture(name="weekly", scope="module")
def _weekly():
    """Fits a rule that knows the weekly pattern."""
    sales = _weekly_demand()
    models = {"weekly": forecast.model("seasonal_mean", period=7)}
    predictor = forecast.Predictor(7, freq="D")
    predictor.fit(sales, models, windows=2, calibration_windows=8)
    return sales, predictor


def test_replay_beats_average_sales_when_days_differ(weekly):
    # Orders every 3 days for the next 3 days meet busy and quiet days.
    sales, predictor = weekly
    stock = dict.fromkeys(sales["unique_id"].unique(), 20)
    plan = forecast.order_plan(
        predictor,
        stock,
        lead_time=2,
        review_every=3,
        shortage_cost=5,
        surplus_cost=1,
        replay=24,
    )
    scores = plan.replay.set_index("rule")
    simple = scores[scores.index.str.startswith("keep")]
    assert scores.loc["plan", "cost"] < 0.9 * simple["cost"].min()
    assert scores["fill_rate"].between(0, 1).all()
    assert "less. It served" in plan.report()


def test_plan_from_a_predictor_covers_demand_as_often_as_asked(weekly):
    sales, predictor = weekly
    stock = dict.fromkeys(sales["unique_id"].unique(), 0)
    settings = dict(lead_time=0, review_every=7, service_level=0.8)
    table = forecast.order_plan(predictor, stock, **settings).table
    level = sales.groupby("unique_id")["y"].mean() * 7
    quantity = table.set_index("unique_id")["quantity"]
    # The true demand of a week follows a Poisson law around its mean.
    kept = stats.poisson.cdf(quantity, level[quantity.index])
    assert kept.mean() == pytest.approx(0.8, abs=0.12)


def test_the_simple_rule_keeps_more_for_slow_deliveries(weekly):
    sales, predictor = weekly
    names = sales["unique_id"].unique()
    waits = {name: 1 + 3 * (place % 2) for place, name in enumerate(names)}
    settings = {"review_every": 3, "replay": 24}
    stock = dict.fromkeys(names, 20)
    slow = forecast.order_plan(predictor, stock, lead_time=waits, **settings)
    same = forecast.order_plan(predictor, stock, lead_time=2, **settings)
    assert slow.replay["rule"].iloc[-1].endswith("more for slow deliveries")
    assert same.replay["rule"].iloc[-1].endswith("days of sales")
    assert slow.replay["rule"].iloc[-2] == "keep 28 days of sales"
