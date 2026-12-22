# Keep selected totals fixed

A retail planner may trust a chain's demand forecast and still need a
target for each store. Top-down allocation keeps the chain forecast fixed.
Middle-out allocation keeps a set of regional forecasts fixed, distributes
them to stores and recomputes the chain total.

Start with observations for **every node**, including the totals. Each
parent must equal the sum of its immediate children on each date. Use one
tree with a single root and one parent per child. For overlapping groups
see [linear reconciliation](reconciliation.md). If you only model stores,
use [bottom-up aggregation](hierarchy.md).

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=48)
day = np.arange(len(dates))
sales = pd.DataFrame(
    {
        "ds": dates,
        "harbor": day % 7 + 20,
        "park": (day * 3) % 11 + 12,
        "campus": day % 5 + 9,
    }
)
sales["city"] = sales["harbor"] + sales["park"]
sales["chain"] = sales["city"] + sales["campus"]
panel = sales.melt(id_vars="ds", var_name="unique_id", value_name="y")
groups = {"chain": ["city", "campus"], "city": ["harbor", "park"]}
result = forecast.run(
    panel,
    {"last": forecast.seasonal(1)},
    horizon=2,
    windows=14,
    step=1,
    ensemble=False,
    select=False,
)

top = forecast.allocate(result, groups, method="history")
middle = forecast.allocate(result, groups, anchors=["city", "campus"])
print(top.future[["unique_id", "ds", "prediction"]])
print(middle.leaderboard)
```

Each path from the root to a leaf must pass through exactly one anchor.
Here, `city` covers two stores while `campus` is its own anchor. With
no anchors specified, the root is fixed. Both calls return new runs with
recomputed scores. The default `level=0.9` recalibrates marginal intervals
from the adjusted errors. Set `level=None` to skip intervals.

## Where the shares come from

- `method="forecast"` uses the original sibling forecasts for the same
  model, origin and horizon. If two stores forecast 30 and 10 and their
  city's forecast is 60, the stores receive 45 and 15.
- `method="history"` uses each sibling's total over eligible **backtest**
  dates. A date counts once across models and overlapping windows, only
  after all siblings' observations for that date were released strictly
  before the forecast origin. Training dates outside the backtest are
  excluded. The first origin typically splits evenly.

Both methods use only positive values as weights and split evenly when
all weights are zero. A negative anchor remains negative. Use this method
for allocating quantities where a common sign among siblings makes sense.

## Allocate joint scenarios

Use [joint paths](paths.md) to carry dependence across stores and leads.
Each draw gets its own forecast shares. To keep regional totals fixed in
each draw, pass the same `anchors` as above.

```python
draws = forecast.paths(result, model="last", num_samples=100, joint=True)
scenarios = forecast.allocate_samples(draws, groups)
wide = scenarios.pivot(
    index=["sample", "horizon"], columns="unique_id", values="prediction"
)
np.testing.assert_allclose(wide["chain"], wide["city"] + wide["campus"])
np.testing.assert_allclose(wide["city"], wide["harbor"] + wide["park"])
print(wide.groupby(level="horizon").quantile(0.95))
```

A sample ID must represent a common scenario across all nodes and leads.
When `source_origin` is present, each draw must use one earlier origin.
Compute marginal quantiles **after** allocation. Quantiles and interval
endpoints need not add up even when every scenario does.
