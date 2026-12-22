# Recommend what each customer should see next

Use this when you have a list of who chose what and when, such as orders,
views or plays, and want a short list of items for each customer. To choose
every step yourself, see [Build your own algorithm](build-your-own-algorithm.md).

## Try it

```python
import numpy as np
import pandas as pd

from falak_ml import recommend

rng = np.random.default_rng(0)
customer = rng.integers(0, 300, 6_000)
# Each customer likes one of four shelves with 25 products.
product = customer % 4 * 25 + rng.integers(0, 25, 6_000)
events = pd.DataFrame(
    {
        "customer": customer,
        "product": [f"p{number}" for number in product],
        "date": pd.date_range("2026-01-01", periods=6_000, freq="20min"),
    }
)

model = recommend.Recommender().fit(events)
print(model.report())
print(model.recommend([5, "someone new"], count=2).round(2).to_string(index=False))
```

This prints:

```text
Tested on what 259 customers chose from 8 Mar 2026 on, which no method had seen.
alike did best: 95% of the customers later chose at least one of the 10 items on their list.
Showing everyone the most popular items reached 20%. NDCG, which also rewards the right order, is 0.468 against 0.050.
The lists show 100% of all items. Customers were not shown these lists, so real clicks can differ.
   customer  rank item  score                               reason
          5     1  p39    1.0 People who chose p25 also chose this
          5     2  p33    0.5 People who chose p32 also chose this
someone new     1  p24    1.0                       Popular lately
someone new     2  p83    0.5                       Popular lately
```

Columns are found by their usual names. Name them yourself if they aren't:
`Recommender(customer="who", item="sku", time="bought_on")`. From the command
line, `falak-ml recommend orders.csv` writes the same lists to a new
folder.

`model.explain(5)` shows every item that was considered for one customer, and
`model.similar("p30")` lists items chosen by the same customers.

## How the test works

The latest fifth of the events is kept apart. Each method learns from the
earlier events, writes a list for every customer, and is scored on what those
customers chose later. The best one is then trained again on all events.
`leaderboard()` shows for every method:

- `ndcg`: how well the lists match later choices, from 0 to 1. A hit near the
  top counts more than one further down. This picks the winner.
- `hit_rate`: the share of customers who later chose at least one listed item.
- `recall`: the share of later choices that were on the list.
- `coverage`: the share of all items that appear on any list.
- `variety`: the part of a list that differs between two customers.
- `worth`: what customers did later with the listed items, per customer, with
  each action counted by its worth.

If no method beats showing everyone the most popular items, the report says so
and `recommend` shows those.

## Views, clicks and purchases

With a column of actions, stronger actions count more, and the lists aim at the
strongest action that occurs at least 100 times. Set your own values with
`weights={"buy": 10, "click": 1, "hide": -20}` and your own aim with
`goal="buy"`. A rating in the upper half of the scale counts as liked. Items a
customer already bought are left out, unless most of the latest choices are such
items, as with food. The report says which it was. Decide it yourself with
`repeat=True` or `repeat=False`.

A table with one row per item, passed as `fit(events, items=products)`, lets
the learned methods use prices, brands and other columns.

## Methods to pick from

`recommend.models()` returns this list.

| Name | What it does | Compared by default |
| --- | --- | --- |
| `popular` | The items most customers chose, for everyone | always |
| `popular-lately` | The most chosen items in the latest events | yes |
| `similar` | Items chosen by the same customers (cosine) | yes |
| `ease` | Learns how strongly each choice speaks for others | yes |
| `alike` | What customers with similar choices chose | yes |
| `learned` | Learns from several methods what customers choose next | yes |
| `worth` | Like learned, but adds up all actions times their worth | with several actions |
| `again` | What the customer chose before | when customers buy items again |
| `sar` | Like similar, but recent and stronger actions count more | no |
| `followed` | What others chose soon after the same choices | no |
| `newest` | The items that came out last | no |
| `als`, `bpr` | Describe customers and items by a few numbers | no, needs `falak-ml[recommend]` |
| `sasrec` | A small neural network that reads choices in order | no, needs `falak-ml[recommend-order]` |

Pick some with `fit(events, models=["similar", "ease"])`. Test your own with
`fit(events, models={"mine": function})`. The function receives the known
events, the customers and the length of a list, and returns a table with the
columns `customer` and `item`, best item first.

## Results on public data

NDCG for lists of 10, each tested on the latest fifth of the events. The last
two rows were kept aside until the methods were nearly final.

| Events | Most popular | Best single method | `learned` or `worth` |
| --- | --- | --- | --- |
| Online Retail II, new items | 0.055 | 0.087 `ease` | 0.118 |
| Online Retail II, repeat purchases | 0.109 | 0.243 `again` | 0.296 |
| Retailrocket shop | 0.009 | 0.037 `alike` | 0.042 |
| Electronics shop | 0.076 | 0.097 `alike` | 0.100 |
| MovieLens 100K | 0.270 | 0.302 `popular-lately` | 0.326 |
| MovieLens 1M | 0.292 | **0.309** `alike` | 0.307 |
| Amazon music reviews | 0.011 | 0.014 `ease` | 0.015 |
| Amazon game reviews | 0.010 | 0.016 `popular-lately` | 0.018 |
| Amazon tool reviews | 0.007 | 0.010 `popular-lately` | 0.013 |

## Check it again later

New items appear and tastes change. Pass the events that came after the
training to see whether the lists still beat the most popular items and still
know what customers choose:

```sh
falak-ml check-model recommender.falak new-orders.csv --trusted
```

In Python, call `checks.check_model(model, new_events)`. See
[Check a finished model](check-a-model.md).

## What to watch out for

- The test shows what customers chose without your lists. Only a live
  comparison shows whether the lists change what they do.
- The winner was picked by this test, so its own score is slightly too good.
- New customers get popular items until they choose something.
- An item that nobody has chosen yet is never on these lists. An algorithm of
  your own can show new items.
- A warning appears when many events share the time at which they were loaded,
  when a column of the item table was counted after the test began, or when your
  own function names items from the future.
- `ease` learns the 5,000 most chosen items.
- Two million events of 100,000 customers and 10,000 items take about 25 seconds
  on one core, and 75 seconds with three kinds of actions.
- Very large networks such as Meta's HSTU and X's Phoenix are left out. They
  need big GPUs, and a small HSTU did no better than `sasrec` in our tests.
