# Forecast products that have no sales yet

A new product has no history to learn from. Earlier products do: they show how
sales start after a launch, and which details go with good or bad sales.
`forecast_new_items` learns from them and forecasts the first days or weeks of
a new product, with a range. Once the product is on sale, its own sales take
over step by step.

Use it for a product with less history than you want to forecast. With more
history, use `forecast.auto` or a `Predictor`.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(1)
items = pd.DataFrame(
    {
        "unique_id": [f"p{number:03}" for number in range(123)],
        "brand": rng.choice(["Alba", "Brio", "Cato"], 123),
        "price": rng.uniform(5, 40, 123).round(2),
    }
)
items.loc[120:, ["brand", "price"]] = [
    ["Alba", 9.0],
    ["Alba", 30.0],
    ["Cato", 9.0],
]
level = items["brand"].map({"Alba": 24, "Brio": 12, "Cato": 4})
level = level * np.sqrt(10 / items["price"]) * rng.lognormal(0, 0.3, 123)
first = rng.integers(0, 340, 123)
first[120:] = [365, 365, 355]
sales = []
for name, size, start in zip(items["unique_id"], level, first):
    age = np.arange(365 - start)
    wanted = size * (1 + 1.5 * np.exp(-age / 6))
    dates = pd.date_range("2025-01-01", periods=365)[start:]
    sales.append(
        pd.DataFrame({"unique_id": name, "ds": dates, "y": rng.poisson(wanted)})
    )
sales = pd.concat(sales)

result = forecast.forecast_new_items(sales, items, horizon=28)
print(result.report())
print(result.table.tail(3).round(1).to_string(index=False))
print(result.leaderboard()[["model", "error", "bias"]].round(2))
```

```text
Forecast 3 products over 28 periods. p122 is expected to sell 152, and between 124 and 178 in 80% of cases.

The models were compared on the 69 latest launches, each forecast from what was known before it.
blend did best: its total was off by 23% of what was sold.
The best simple average was off by 28%, so the details take away 18% of its error.
Ranges are meant to hold 80% of all launches. They held 83% of 42 launches at the start of sales.

Notes:
- 2 products were sold from the start of the data and can't show how a launch begins.
- Products that are already on sale get a mix of this forecast and their own sales. The weight comes from past launches.
unique_id     launch  periods_on_sale  sold  expected  lower  upper
     p122 2025-12-22               10  78.0     151.9  124.2  177.9
     p120 2026-01-01                0   0.0     815.2  553.1 1091.2
     p121 2026-01-01                0   0.0     611.5  413.4  816.0
      model  error  bias
0     blend   0.23 -0.03
1   boosted   0.24 -0.05
2    linear   0.24 -0.02
3    forest   0.26 -0.03
4  category   0.28 -0.06
5   average   0.62 -0.11
```

`p120` and `p121` start on the first of January and have no sales. `p122` was
launched ten days earlier.

## The two tables

`sales` holds `unique_id`, `ds` and `y`. A period without a row, or with a blank
`y`, counts as unknown. If a missing row means that nothing was sold, add zeros
first, such as with `clean_data(sales, combine="sum", empty=0)`.

`items` holds one row per product, old and new, with any details you know:
category, brand, price, size or a short text. A column `launch` with the first
day of sale is optional. Without it, an old product was launched at its first
sale, and a new one starts now. Pass `None` if you know nothing about them.

## How to read the result

| Column of `result.table` | Meaning |
|---|---|
| `launch` | First day of sale, given or found |
| `periods_on_sale`, `sold` | What the product has shown so far |
| `expected` | Total of the next `horizon` periods |
| `lower`, `upper` | Range that should hold the total in 80% of cases. Set `level` to change it |

`result.future` has the same by period. `result.similar()` names the earlier
launches that look most alike. `result.predict(more_items)` forecasts further
products without comparing the models again.

`result.paths()` returns possible sales for [order_plan](order-plan.md), which
turns them into a first order.

## Models

| Name | What it does |
|---|---|
| `average` | Average of all earlier launches. Always compared |
| `category` | Average of the launches in the category that says most. Always compared |
| `linear` | Each detail raises or lowers sales by a percentage |
| `forest` | Averages the launches that a random forest finds alike |
| `boosted` | Boosted trees on the details and the time since the launch |
| `blend` | Mean of the models that use all details |
| `nearest` | Average of the 20 closest launches. Only if you ask for it |

`forecast.new_item_models()` lists them. Pick some with
`models=["linear", "forest"]`, or add your own with
`models={"mine": regressor}`. A scikit-learn regressor learns the total of each
launch. A function gets `(inputs, curves, new)` and returns one row of sales per
new product.

The models are compared on later launches only. Each one is forecast from what
was known before it started, and the best model is used. If no model beats the
averages, the report says so.

## What to expect

New products are hard to forecast. This is the average miss of the total over
the first 8 or 12 weeks, as a share of sales, on three public data sets.

| Data | Launches | `average` | `category` | `linear` | `forest` | `boosted` | `blend` |
|---|---|---|---|---|---|---|---|
| M5, food and household goods, daily | 962 | 105% | 101% | 93% | 95% | 93% | 92% |
| M5, weekly | 956 | 105% | 101% | 92% | 95% | 93% | 92% |
| Online Retail II, gifts, weekly | 597 | 88% | 88% | 81% | 79% | 80% | 79% |
| VN2, stores and products, weekly | 96 | 64% | 64% | 66% | 62% | 61% | 61% |

Details take away about a tenth of the error, not more. The first sales help far
more. The next table shows the miss for the following 12 weeks, after some weeks
on sale.

| Data | Weeks on sale | Launch forecast alone | Own average alone | Both, as used here |
|---|---|---|---|---|
| M5 | 2 | 91% | 60% | 54% |
| M5 | 4 | 91% | 40% | 38% |
| M5 | 12 | 88% | 30% | 28% |
| Online Retail II | 2 | 81% | 67% | 60% |
| Online Retail II | 4 | 80% | 63% | 45% |

After a single day of sales, the launch forecast alone was slightly better on M5
(91% against 93%). After a single week it was on Online Retail II (80% against
82%).

## Watch out

- At least 12 earlier launches with sales over the whole horizon are needed, and
  a hundred are much better.
- Ranges meant to hold 80% held 69% to 85% of launches at the start, and 67% to
  80% on M5 after some weeks on sale.
- The month of a launch counts only with a year of sales or more. Holidays and
  promotions are not known to the models.
- Leave out details that are only known later, such as sales of the first week or
  the final price. A detail that nearly gives the answer away raises a
  `LeakageWarning`.
- A product that takes sales from an older one is not noticed.
