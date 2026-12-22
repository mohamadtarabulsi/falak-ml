# Forecast totals from joint samples

For a sum such as daily demand across stores, each simulated day must add up
within the same scenario. Use the same sample ID across stores and leads for
a given model and origin. Matching integer labels alone cannot establish
dependence. Use [joint simulation](joint.md) to generate coupled paths.

```python
import datetime

import pandas as pd

from falak_ml.forecast.sample_hierarchy import (
    aggregate_samples,
    reconcile_samples,
)

date = pd.Timestamp("2026-04-03")
stores = pd.DataFrame({
    "origin": date, "ds": date, "horizon": 1, "model": "sales",
    "unique_id": ["east", "east", "west", "west"],
    "sample": [0, 1, 0, 1],
    "prediction": [10., 20., 30., 20.],
})
groups = {"region": ["east", "west"]}
paths = aggregate_samples(stores, groups, include_members=True)
assert paths.loc[paths.unique_id == "region", "prediction"].tolist() == [40, 40]

# Suppose a separate regional forecast gives 43 units in both scenarios.
paths.loc[paths.unique_id == "region", "prediction"] = 43.
fixed = reconcile_samples(paths, groups)
by_store = fixed.pivot(index="sample", columns="unique_id", values="prediction")
assert (by_store.east + by_store.west == by_store.region).all()
assert by_store.region.tolist() == [42, 42]
```

In this example the regional sum is constant despite variable store demand.
Compute quantiles after aggregation. Adding each store's high quantile would
overstate the high quantile of the total.

- `aggregate_samples` returns new groups by default. For historical forecasts,
  a total's observed value becomes available when its last member is released.
- `reconcile_samples` requires input paths for all levels. Ordinary least
  squares minimizes the sum of squared adjustments. Set `method="wls"` with
  `variances={"east": 1, "west": 1, "region": 4}` to allow larger adjustments
  for less precise series. Supply forecast error variances estimated before
  the first origin. Reconciliation also supports nested groups and checks for
  cycles, repeated leaves and contradictory observations.

Both operations require a complete grid of string series IDs, origins and
leads with matching target dates. Each model is handled separately. Linear
reconciliation can yield negative values and does not preserve integer counts.

## Learn weights from earlier paths

When you forecast all levels, you can use historical sample means to
estimate the error covariance for [reconciliation](reconciliation.md).
Here are five previous forecasts with varying store and regional errors.

```python
import numpy as np

historical = []
for offset, mistakes in enumerate(
    [(1, -2, 2), (0, 2, -3), (-2, -1, 1), (1, 0, -1), (0, 1, 2)], start=1
):
    day = date - datetime.timedelta(days=offset)
    errors = dict(zip(["east", "west", "region"], mistakes))
    actual = paths.unique_id.map({"east": 15, "west": 25, "region": 40})
    historical.append(paths.assign(
        origin=day, ds=day, actual=actual, available_at=day,
        prediction=actual + paths.unique_id.map(errors) + 2 * paths["sample"] - 1,
    ))
history = pd.concat(historical, ignore_index=True)
adjusted = reconcile_samples(
    paths, groups, method="mint_shrink", history=history
)
table = adjusted.pivot(index="sample", columns="unique_id", values="prediction")
np.testing.assert_allclose(table.east + table.west, table.region)
```

Each historical origin contributes one error vector per model and lead,
regardless of draw count. The entire vector must be released strictly before
the forecast origin. The same adjustment matrix applies to every draw at that
origin. For rolling evaluation, pass the historical paths with `actual` and
`available_at` directly as the first argument and omit `history`.
