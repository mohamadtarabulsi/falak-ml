# SPDX-License-Identifier: SUL-1.0
"""Tests how order plans are replayed, scored and tuned on past dates."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _demand_paths as demand_paths
from falak_ml.forecast import _order_score as order_score
from falak_ml.forecast import _order_shelf as order_shelf
from falak_ml.forecast import _order_sources as order_sources


def _sales(items, days, freq="D", seed=0):
    """Returns whole sales that repeat every seven periods."""
    rng = np.random.default_rng(seed)
    wave = 1 + 0.8 * np.sin(2 * np.pi * np.arange(days) / 7)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": f"i{index}",
                    "ds": pd.date_range("2024-01-07", periods=days, freq=freq),
                    "y": rng.poisson(level * wave),
                }
            )
            for index, level in enumerate(rng.uniform(5, 30, items))
        ],
        ignore_index=True,
    )


@pytest.fixture(name="past", scope="module")
def _past():
    """Repeats the forecasts of one rule on past dates."""
    sales = _sales(6, 200)
    models = {"weekly": forecast.model("seasonal_mean", period=7)}
    predictor = forecast.Predictor(7, freq="D")
    predictor.fit(sales, models, windows=2, calibration_windows=8)
    return order_sources.read(predictor, None, None, 3, 16).past


def test_a_past_date_shows_nothing_that_came_later(past):
    place = len(past.origins) // 2
    now = past.origins[place]
    rows = past.rows.copy()
    later = rows["ds"] >= now
    assert later.any() and (~later).any()
    rows.loc[later, "actual"] = 1e6
    rows.loc[rows["origin"] > now, "prediction"] = 1e6
    changed = dataclasses.replace(past, rows=rows)
    position = past.dates.get_loc(now)
    honest = past.view(now, position)
    found = changed.view(now, position)
    np.testing.assert_array_equal(honest.point, found.point)
    np.testing.assert_array_equal(honest.errors.vectors, found.errors.vectors)
    np.testing.assert_array_equal(honest.errors.size, found.errors.size)
    following = past.origins[place + 3]
    position = past.dates.get_loc(following)
    assert changed.view(following, position).errors.size.max() > 1e5


def test_whole_weeks_of_past_errors_stay_together():
    # Each past week was off by the same number on all of its days.
    rng = np.random.default_rng(3)
    origins = pd.date_range("2025-01-06", periods=40, freq="7D")
    shocks = rng.choice([-30, 30], 40)
    rows = pd.DataFrame(
        {
            "unique_id": "a",
            "origin": origins.repeat(7),
            "ds": pd.date_range("2025-01-06", periods=280),
            "horizon": np.tile(np.arange(1, 8), 40),
            "prediction": 100.0,
            "actual": 100.0 + shocks.repeat(7),
        }
    )
    ids, point = pd.Index(["a"]), np.full((1, 7), 100.0)
    errors = demand_paths.Errors.read(rows, ids, point)
    edges = pd.date_range("2025-10-13", periods=8)
    demand = demand_paths.Demand(ids, edges, errors.whole, point, errors)
    total = demand.paths(np.array([0]), 40)[0].sum(axis=1)
    assert np.unique(total.round(-1)).tolist() == [490, 910]


def test_shelf_sells_the_oldest_units_and_throws_away_the_rest():
    rng = np.random.default_rng(1)
    life = np.array([1, 2, 5, np.inf])
    stock = np.array([8.0, 3, 20, 4])
    shelf = order_shelf.Shelf(stock, 40, life)
    piles = [[(units, keeps)] for units, keeps in zip(stock, life)]
    for step in range(40):
        units, demand = rng.poisson(6, 4) * 1.0, rng.poisson(5, 4) * 1.0
        if step % 3 == 0:
            shelf.order(units, np.full(4, step))
        shelf.play(step, demand)
        for item in range(4):
            if step % 3 == 0:
                piles[item].append((units[item], life[item]))
            wanted, kept, old = demand[item], [], 0.0
            for count, keeps in sorted(piles[item], key=lambda pile: pile[1]):
                sold = min(count, wanted)
                wanted -= sold
                if keeps == 1:
                    old += count - sold
                elif count > sold:
                    kept.append((count - sold, keeps - 1))
            piles[item] = kept
            assert shelf.missing[item, step] == wanted
            assert shelf.expired[item, step] == old
            assert shelf.left[item, step] == sum(pile[0] for pile in kept)
    assert shelf.expired[:3].sum(axis=1).min() > 0
    assert shelf.expired[3].sum() == 0


def _bread(shelf_life):
    """Replays orders of an item that is baked for a week or for a day."""
    sales = _sales(2, 220, seed=2)
    models = {"weekly": forecast.model("seasonal_mean", period=7)}
    predictor = forecast.Predictor(7, freq="D")
    predictor.fit(sales, models, windows=2)
    plan = forecast.order_plan(
        predictor,
        {"i0": 0, "i1": 0},
        lead_time=0,
        review_every=3,
        shortage_cost=1,
        surplus_cost=1,
        shelf_life=shelf_life,
        replay=16,
    )
    return plan.replay.set_index("rule")


def test_units_thrown_away_cost_money():
    short, long = _bread(2), _bread(None)
    assert (long["expired"] == 0).all()
    simple = [name for name in short.index if name.startswith("keep 28")]
    row = short.loc[simple[0]]
    # A month of stock that keeps two days ends up in the bin.
    assert row["expired"] > 200
    assert row["cost"] >= row["expired"]
    assert short.loc["plan", "expired"] < 0.1 * row["expired"]


def test_plan_from_a_run():
    sales = _sales(4, 200)
    result = forecast.run(
        sales,
        {"weekly": forecast.model("seasonal_mean", period=7)},
        horizon=6,
        windows=30,
        step=3,
    )
    stock = {name: 5 for name in sales["unique_id"].unique()}
    settings = dict(lead_time=2, review_every=3)
    plan = forecast.order_plan(result, stock, replay=20, **settings)
    assert plan.table["order_now"].all()
    assert (plan.replay["rule"] == "plan").any()
    chosen = forecast.order_plan(result, stock, model="weekly", **settings)
    pd.testing.assert_series_equal(
        forecast.order_plan(result, stock, **settings).table["quantity"],
        chosen.table["quantity"],
    )
    with pytest.raises(ValueError, match="No model 'magic'"):
        forecast.order_plan(result, stock, model="magic", **settings)
    with pytest.raises(ValueError, match="Set step=6"):
        forecast.order_plan(
            result, stock, lead_time=0, review_every=6, replay=20
        )


def test_weekly_sales_with_lead_times_in_days():
    sales = _sales(3, 120, "W-SUN")
    models = {"mean": forecast.model("seasonal_mean", period=7)}
    predictor = forecast.Predictor(4, freq="W-SUN")
    predictor.fit(sales, models, windows=2, calibration_windows=8)
    stock = {name: 0 for name in sales["unique_id"].unique()}
    plan = forecast.order_plan(predictor, stock, lead_time=10, review_every=14)
    today = sales["ds"].max() + pd.Timedelta(7, "D")
    assert (plan.table["arrives"] == today + pd.Timedelta(10, "D")).all()
    # Ten days are rounded up to two weeks, so the order serves two more.
    average = sales.groupby("unique_id")["y"].mean()
    ratio = plan.table.set_index("unique_id")["expected_demand"] / average
    assert ratio.between(1.5, 2.5).all()


def _summaries(kept):
    """Wraps the share of kept items per order date like a replay does."""
    return {
        setting: {
            "kept": np.array(values),
            "covered": float(np.mean(values)),
            "costs": 1 - np.array(values),
            "cost": 1 - float(np.mean(values)),
        }
        for setting, values in kept.items()
    }


def test_safety_changes_only_on_clear_evidence():
    # pylint: disable=protected-access
    low = np.array([0.7, 0.72, 0.68, 0.71, 0.69, 0.7])
    plans = _summaries(
        {0.0: low, 0.5: low + 0.1, 1.0: low + 0.2, 1.5: low * 1.4}
    )
    assert order_score._safest(plans, 0.9, False) == 1.0
    assert order_score._safest(plans, 0.71, False) == 0.0
    assert order_score._safest(plans, 0.99, False) == 1.5
    assert order_score._safest(plans, 0.9, True) == 1.5
    noisy = _summaries(
        {0.0: [0.9, 0.2, 1, 0.3, 0.9, 1], 0.5: [0.3, 1, 0.9, 1, 0.9, 0.4]}
    )
    assert order_score._safest(noisy, 0.8, True) == 0.0
