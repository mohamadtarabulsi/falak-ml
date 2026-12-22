# Find groups of customers, products or series

Use `GroupFinder` to answer "Which customers or products behave alike?". It
tries several methods and numbers of groups, tests them on rows they haven't
seen, and says so if there are no real groups.

## Start with a table

Pass one row per customer. Numbers, categories, dates, short text and gaps
all work. Name the column with the customer, so that it isn't used as a trait.

```python
import numpy as np
import pandas as pd

from falak_ml.groups import GroupFinder

rng = np.random.default_rng(0)
kind = rng.choice(3, size=600, p=[0.5, 0.3, 0.2])
customers = pd.DataFrame(
    {
        "customer": [f"c{number}" for number in range(600)],
        "visits": rng.normal(np.array([6, 20, 7])[kind], 1.5).round(1),
        "basket": rng.normal(np.array([25, 22, 90])[kind], 6).round(2),
        "city": rng.choice(["Rome", "Oslo", "Lima"], size=600),
    }
)
finder = GroupFinder("customer").fit(customers)
print(finder.report())
print(finder.predict(customers.head(3)).tolist())
```

```text
3 groups in 600 rows, found by focused.
Two halves of the rows, divided separately, agreed 1.00, where 1 is perfect and 0 is chance. Between the two closest groups, 98% of the usual rows are missing.
Group 1, 46% of rows (274): visits is low (5.9 against 14.8) and basket is low (25.2 against 48.7).
Group 2, 32% of rows (191): visits is 3.2 times the usual (20.0 against 6.2) and basket is low (21.6 against 44.2).
Group 3, 22% of rows (135): basket is 3.8 times the usual (90.0 against 23.8) and visits is low (6.8 against 11.4).
7 of the rows are far from all others. See outliers().
[2, 1, 1]
```

Group 1 is always the largest. `predict` places new rows in the same groups.

## Read the result

- `leaderboard()` lists every method and number of groups. `stability` says
  how well two halves of the rows agree, from 0 (chance) to 1. `separation` is
  the share of rows missing between the two closest groups. `surety` says how
  far that gap is from chance. `real` is true if the groups pass both tests.
- `describe()` and `differences()` say what sets each group apart.
- `members(2)`, `sizes()` and `outliers()` list items.
- `map()` gives a flat position per item, and `plot()` draws it. The plot needs
  `python -m pip install "falak-ml[diagnostics]"`.
- `columns()` shows how each column was read and why any was left out.

If there are no clear groups, the report says so and all rows are in group 1.
Pass `groups=3` to cut them up anyway, with arbitrary borders.

## Check the groups later

Some months later, [`checks.check_model`](check-a-model.md) tells whether the same
groups still hold. It places the newer items and looks at who changed group,
whether a group grew, and whether the groups come back in the new data alone.

```python
from falak_ml import checks

later = customers.assign(visits=customers["visits"] + 3)
print(checks.check_model(finder, later, checks=["moves", "again"]))
```

```text
Model check (groups): 2 passed

PASS         Items stay in their group: 4% of the 600 rows known from fit are in another group now.
PASS         The same groups come back in new data: Groups found in this data alone agree 87% with the old ones, where 0% is chance.
```

On the command line, save the model with `finder.save("groups.falak")` and use
`falak-ml check-model groups.falak later.csv --trusted`. For purchases, pass as
many days as in `fit`, since counts grow with time.

## Group series or purchases

A table with several dates per store or product is grouped by how each series
moves: growth, weekdays, months, spikes and zeros. Size is left out. A list of
purchases is turned into one row per customer: days since the last purchase,
number of purchases, spending and rhythm.

The columns are found by their usual names, such as `Customer ID`, `Order Date`
and `Amount`, and the report says which ones it used. To choose them yourself,
write `GroupFinder(id="shop", time="day", value="sales")`.

## Use the groups in a forecast

Pass `before=` with the first date you want to forecast. The groups then can't
know what happens later. `add_to` writes the group next to every row, here as
0 and 1. Half of these shops sell most on weekends.

```python
from falak_ml.forecast import Predictor

sales = pd.DataFrame(
    {
        "unique_id": np.repeat([f"shop {shop}" for shop in range(60)], 84),
        "ds": np.tile(pd.date_range("2025-01-06", periods=84), 60),
    }
)
busy = (sales["ds"].dt.day_of_week >= 5) == (sales.index // 84 % 2 == 1)
size = np.repeat(rng.uniform(10, 200, 60), 84)
sales["y"] = size * np.where(busy, 1.6, 0.7) * rng.normal(1, 0.3, len(sales))

first = "2025-03-24"
finder = GroupFinder().fit(sales, before=first)
print("\n".join(finder.describe()))
history = finder.add_to(sales[sales["ds"] < first], flags=True)
predictor = Predictor(horizon=7, freq="D", static=["group 2"]).fit(history)
print(predictor.predict()[["unique_id", "ds", "prediction"]].head(2).round(1))
```

```text
Group 1, 50% of series (30): is lower on Saturday (-47% against +63%), is lower on Sunday (-48% against +71%) and is higher on Wednesday (+20% against -29%).
Group 2, 50% of series (30): is higher on Saturday (+63% against -47%), is higher on Sunday (+71% against -48%) and is lower on Wednesday (-29% against +20%).
  unique_id         ds  prediction
0    shop 0 2025-03-24       348.4
1    shop 0 2025-03-25       358.3
```

On 4 made-up sets of 60 shops like these, the error of the automatic forecast
fell by 3% to 6%. If there is only one group, `flags=True` adds no column.

For [`TablePredictor`](tables.md), fit the finder on the training rows without
the answer column. Then add `finder.predict(rows).to_numpy()` as a column to
the training rows and to the new rows.

## From the command line

```sh
falak-ml groups orders.csv
```

This prints the report and saves the groups, what sets them apart and the model
in a new folder. Name the columns with `--id`, `--time` and `--value` if the
report shows the wrong ones.

## Models to pick from

`groups.models()` returns this list. Pick with `fit(data, ["ward"])`, or pass
your own scikit-learn clusterer with `fit(data, {"mine": Birch()})`.

| Name | Finds | Compared by default |
| --- | --- | --- |
| `k_means` | Round groups around an average | yes |
| `gaussian_mixture` | Overlapping groups of different sizes and slants | yes |
| `focused` | K-means that learns which columns matter | yes |
| `ward` | Merges the most similar groups step by step | yes |
| `hdbscan` | Crowded areas of any shape, leaves odd rows out | yes |
| `k_medoids` | Groups around a typical row, by the Gower distance | no |
| `spectral` | Chains of neighbors, any shape | no |
| `correlation` | Series that rise and fall on the same dates | no |
| `dtw` | Series of the same shape, even if peaks come a little earlier | no |

`correlation` and `dtw` (dynamic time warping) compare curves and need series.

## How often is it right?

We tested the default methods on made-up data that was not used to build them:
tables with 2 to 14 columns, daily and monthly series, and purchases. The table
shows how often each rule named the planted number of groups.

| Data | Data sets | Falak | Silhouette | Gap statistic |
| --- | --- | --- | --- | --- |
| No groups | 475 | 100% | 0% | 91% |
| Clear groups | 146 | 97% | 80% | 78% |
| Groups that touch | 59 | 90% | 51% | 92% |
| Sizes of 75%, 20% and 5% | 29 | 69% | 55% | 28% |
| 10 of 14 columns are noise | 28 | 79% | 25% | 43% |
| Moons and rings | 56 | 82% | 18% | 50% |
| Series and purchases | 112 | 92% | 46% | 43% |

The others are common rules for k-means. The silhouette can't answer "one
group". When Falak was wrong here, it named too few groups, never too many. It
does so with real data too: it finds 2 of the 3 kinds of wine and 5 of the 10
digits in the samples of scikit-learn.

## What to watch out for

- Groups describe the past. A customer can change groups later.
- At least 20 items are needed. Groups with less than about 40 items, or 5% of
  all items, often stay part of a larger one.
- Copies of the same row make any groups look steady. Remove them first.
- A table of categories alone is harder. Unrelated categories raised no false
  alarm in 57 tests, but answers that all follow one opinion did in 3 of 29.
- With more than 4,000 items, a random sample shapes the groups and the rest
  are placed in them. 100,000 rows with 20 columns take about 20 seconds.
- Opening a saved finder with `GroupFinder.load(path, trusted=True)` can run
  code. Only open files from people you trust.
