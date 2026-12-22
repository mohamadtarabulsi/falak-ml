# SPDX-License-Identifier: SUL-1.0
"""Tests the warnings about inputs that give the later choices away."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import recommend
from falak_ml.forecast._input_leaks import LeakageWarning

_START = pd.Timestamp("2026-01-01")


def _events(seed=0, count=8_000) -> pd.DataFrame:
    """Makes a shop whose best sellers change every month."""
    rng = np.random.default_rng(seed)
    day = np.sort(rng.random(count) * 90)
    item = (rng.zipf(1.4, count) + (day // 30).astype(int) * 37) % 120
    return pd.DataFrame(
        {
            "customer": rng.integers(0, 400, count),
            "item": item,
            "time": _START + pd.to_timedelta(day, unit="D"),
        }
    )


def _items(events) -> pd.DataFrame:
    """Lists honest facts that also go with sales."""
    rng = np.random.default_rng(1)
    past = events[events["time"] < events["time"].quantile(0.8)]
    sold = past["item"].value_counts().reindex(range(120), fill_value=0)
    first = events.groupby("item")["time"].min().reindex(range(120))
    return pd.DataFrame(
        {
            "item": range(120),
            "price": rng.random(120) * 50,
            "sold_before": sold.to_numpy(),
            "about_sold": sold.to_numpy() * rng.lognormal(0, 0.5, 120),
            "day_out": (first - _START).dt.days.to_numpy(),
        }
    )


@pytest.mark.filterwarnings("error::UserWarning")
def test_honest_columns_and_times_pass():
    events = _events()
    items = _items(events)
    recommend.Recommender().fit(events, ["similar"], items=items)
    recommend.Pipeline("similar", score="order").fit(events, items=items)
    # A day has only one time when a shop writes down dates.
    days = events.assign(time=events["time"].dt.normalize())
    recommend.Recommender().fit(days, ["similar"])


@pytest.mark.parametrize("way", ["recommender", "pipeline", "compare"])
def test_totals_that_include_later_sales_are_found(way):
    events = _events()
    totals = events["item"].value_counts().reindex(range(120), fill_value=0)
    items = _items(events).assign(sold=totals.to_numpy())
    steps = recommend.Pipeline("similar", score="order")
    with pytest.warns(LeakageWarning, match="item column 'sold'") as caught:
        if way == "recommender":
            recommend.Recommender().fit(events, ["similar"], items=items)
        elif way == "pipeline":
            steps.fit(events, items=items)
        else:
            recommend.compare(steps, events=events, items=items)
    assert len(caught) == 1


def test_times_of_loading_are_found():
    events = _events()
    old = events.index < 2_500
    events.loc[old, "time"] = _START
    with pytest.warns(LeakageWarning, match="31% .* same time, 1 Jan 2026"):
        recommend.Recommender().fit(events, ["similar"])


def test_own_code_that_names_future_items_is_found():
    events = _events()
    fresh = events["time"] > events["time"].quantile(0.9)
    events.loc[fresh & (events.index % 9 == 0), "item"] = 500

    def cheat(known, customers, count):
        del known, count
        return pd.DataFrame({"customer": customers, "item": 500})

    with pytest.warns(LeakageWarning, match="cheat suggested 500 before"):
        recommend.Recommender().fit(events, {"cheat": cheat})
    # An item table can hold items that nobody has chosen yet.
    items = pd.DataFrame({"item": [*range(120), 500], "price": 5.0})
    recommend.Recommender().fit(events, {"new": cheat}, items=items)


def test_own_items_that_do_not_exist_are_refused():
    def wrong(known, customers, count):
        del known, count
        return pd.DataFrame({"customer": customers, "item": "shoes"})

    with pytest.raises(ValueError, match="none of the items from wrong, such"):
        recommend.Recommender().fit(_events(), {"wrong": wrong})
