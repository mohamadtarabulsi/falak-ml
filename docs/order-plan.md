# Decide what to order today

`order_plan` turns a demand forecast and the units on hand into one line per
item: order now or not, how many, and how likely it is to run out first.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(0)
day = np.arange(330)
wave = 1 + 0.6 * np.sin(2 * np.pi * day / 7)
sales = pd.concat(
    pd.DataFrame(
        {
            "unique_id": item,
            "ds": pd.date_range("2025-01-01", periods=330),
            "y": rng.poisson(level * wave),
        }
    )
    for item, level in {"bread": 30, "milk": 12, "tea": 3}.items()
)
stock = pd.DataFrame(
    {
        "unique_id": ["bread", "milk", "tea"],
        "on_hand": [70, 25, 40],
        "lead_time": [2, 2, 4],
        "pack_size": [10, 6, 1],
    }
)

predictor = forecast.Predictor(7)
predictor.fit(sales, preset="fast", calibration_windows=8)
plan = forecast.order_plan(
    predictor,
    stock,
    review_every=3,
    shortage_cost=5,
    surplus_cost=1,
    replay=30,
)
print(plan.report())
print(plan.table[["unique_id", "quantity", "reorder_date", "days_left"]])
print(plan.replay[["rule", "cost", "fill_rate"]].round(2).to_string())
```

```text
Order 2 of 3 items today, 126 units in total.
Likely to run out before an order placed today arrives: milk (99%), bread (97%).
On later past dates the plan cost 52.18 per order date, against 76.12 for the best simple rule (keep 5.5 days of sales, more for slow deliveries): 31.5% less. It served 96.5% of demand (simple rule 95.3%) with 65.41 units in stock on average (simple rule 80.71).
  unique_id  quantity reorder_date  days_left
0      milk        36   2025-11-27        1.4
1     bread        90   2025-11-27        1.6
2       tea         0   2025-12-03       14.0
                                               rule     cost  fill_rate
0                                              plan    52.18       0.96
1                             keep 28 days of sales  1042.82       1.00
2  keep 5.5 days of sales, more for slow deliveries    76.12       0.95
```

The forecast has to reach the delivery after the next one: the longest lead
time plus the days until the next chance to order. Here that is 4 + 3 = 7.

## How the quantity is chosen

An order placed today arrives after the lead time and has to last until the
next one can arrive. The plan plays that time many times over with past
forecast errors, whole stretches of days at once, because a week that starts
high tends to stay high. Adding up a safe quantity for each day would order too
much.

- `service_level=0.95` (the default) orders enough for 95 of 100 cases.
- `shortage_cost` and `surplus_cost` say what a missing and a left-over unit
  cost. The share of cases to cover is then shortage / (shortage + surplus).

## Settings

Each setting is a number for all items, a column of the stock table with the
same name, or a mapping from item to number.

| Setting | Meaning |
|---|---|
| `lead_time` | Days until delivery. A list or table of past lead times makes it uncertain |
| `review_every` | Days until the next chance to order |
| `on_order` | Table of deliveries on their way: `unique_id`, `ds`, `quantity` |
| `pack_size`, `minimum_order` | What the supplier accepts |
| `maximum_stock`, `shelf_life` | What the shelf holds, and how many days a unit keeps |
| `budget` with `unit_cost` | Money for all items together |
| `space` with `unit_size` | Space for all items together |

## The table

| Column | Meaning |
|---|---|
| `quantity` | Units to order now |
| `reorder_date` | First chance to order at which the item needs an order |
| `days_left` | Days until the shelf is empty without a new order, in the middle case |
| `chance_out_before` | Chance to run out before this order arrives. Ordering more does not help |
| `chance_out_after` | Chance to run out between this delivery and the next one |
| `limited_by` | The limit that cut the order, if any |

## Test it on past dates

`replay=30` repeats the last 30 order dates with only what was known on each of
them. The earlier half chooses how safe to be, and the later half compares the
plan with keeping a fixed number of days of average sales, more for items with
a long lead time. If the simple rule does as well, the report says so. Then use
the simple rule.

| Column of `plan.replay` | Meaning |
|---|---|
| `cost` | Missing and left-over units per order date, times their costs. Units thrown away count as left over |
| `fill_rate` | Share of the demand that was served |
| `days_out` | Share of days on which something was missing |
| `covered` | Share of orders that lasted until the next delivery |
| `average_stock` | Units on hand at the end of a day |
| `expired` | Units thrown away per order date, with a `shelf_life` |

The predictor chose its models on recent dates, and the replay uses some of
the same dates. That makes the plan look a little better than it will be.

## Does it help?

We played the VN2 inventory contest: 599 products in stores, one order a week,
delivery after two weeks, and a missing unit that costs five times as much as
holding one for a week. The lowest cost wins.

| Rule | Cost of six weeks |
|---|---|
| Benchmark of the contest | 4,334 |
| Order up to 3 weeks of the 13-week average | 4,174 |
| Order up to 3.5 weeks, the best number in hindsight | 3,994 |
| `order_plan` with the 13-week average as forecast | 4,150 |
| `order_plan` with a default `Predictor` | 3,977 |

The plan saved 8% against the benchmark. A simple rule with just the right
number of weeks came within 0.4% of it, but nobody knew that number before.
With a poor forecast the plan lost to that rule.

## From the command line

```bash
falak-ml order-plan sales.csv --stock stock.csv --review-every 3 --replay 26
```

The sales file can have any column names, as in [automatic mode](auto.md), which
makes the forecast. The stock file names each item with the same columns:

```text
Store,Product,On hand,Lead time,Pack size
Austin,Mug,60,3,12
Austin,Lamp,40,3,4
```

`orders.csv` in the new folder `sales-order-plan` has one line per item, next to
the forecast and its report. If the sales file shows the units left each day,
[sold-out days](out-of-stock.md) are found by themselves. A list of single sales
is added up.

In Python, the same is
`forecast.order_plan(forecast.auto("sales.csv", 10), "stock.csv", review_every=3)`.

## Watch out

- Sales that the shelf could not serve count as lost, not as postponed.
- A shared budget is split almost, not exactly, as well as possible when items
  come in large packs.
- A new product has no errors of its own to learn from. Pass the paths of
  [forecast_new_items](new-products.md) instead of a predictor.
- The replay needs a Predictor or the result of `forecast.run`. Sample paths
  give a plan but no replay.
