# Combine local, regional and global lags in Polars

A store can share seasonal patterns with its region and respond to changes
in total demand across all stores. Supply one `LagGroup` per pool in
`group_lag_transforms`. Each plan computes shared predictors from daily
group totals, averages or individual observations. The model can use local
lags alongside any combination of shared predictors.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt

data = pl.DataFrame(
    [
        {
            "unique_id": shop,
            "ds": day,
            "y": float(10 + day % 7 + shop * 2),
            "region": shop // 2,
        }
        for shop in range(4)
        for day in range(42)
    ]
)
global_total = forecast.LagGroup(
    {1: [lt.Lag(1)]}, groupby=(), time_agg="sum"
)
regional_mean = forecast.LagGroup(
    {1: [lt.RollingMean(7)]}, groupby=["region"], time_agg="mean"
)
regional_spread = forecast.LagGroup(
    {1: [lt.RollingStd(7)]}, groupby=["region"], time_agg=None
)
model = forecast.fit_polars(
    data.lazy(),
    {"ridge": Ridge()},
    freq=1,
    horizon=3,
    strategy="recursive",
    lags=[1, 7],
    group_lag_transforms=[global_total, regional_mean, regional_spread],
)
predictions = model.predict()
assert predictions.height == 12

with TemporaryDirectory() as folder:
    path = Path(folder) / "shops.falak"
    model.save(path)
    restored = forecast.PolarsFitted.load(path)
    assert restored.predict().equals(predictions)
```

The first shared predictor is yesterday's total demand across the four
stores. The second is a seven-day rolling average of daily regional means.
The third computes the sample standard deviation of all 14 store readings
during a full week in a region. Even if the regional means stay constant,
the third predictor captures how much stores differ from one another.
The recursive fit predicts all stores for one day before computing the next
day's totals. Direct fits use only the observations available at the issue
date for all leads.

## Keeping individual readings

Set `time_agg=None` to pool raw observations. The window length counts
dates and `min_samples` counts readings. In the example, the seven-reading
default can be met after four days with two stores. Set
`min_samples=14` to wait for a full week of both stores. The feature is
unavailable at an issue date if any reading in its window is still
unpublished.

Rolling and expanding windows, including seasonal variants, support raw
pooling. Use an explicit daily reduction for point lags, exponentially
weighted means and custom `PolarsWindow` transforms. These transforms need
one value per date.

## Choosing and updating groups

- Use `groupby=()` for the whole panel or give static label columns such
  as `["region", "channel"]`. Set `time_agg` to `sum`, `mean`, `min`,
  `max` or `count`. Keep the top-level `groupby` and `time_agg` defaults
  when passing a sequence of plans. For one pool, the existing mapping
  shorthand with top-level grouping options still works.
- Groups can overlap. A store can be part of a region and a channel.
  Subsets and partial updates must include all members of each affected
  group. With a global total, every store needs to advance together.
- Pass the same options to `polars_cv` or `tune_polars` to evaluate them
  at historical cutoffs. Different candidates can use different plans
  through `configurations`. The input must include their label columns.
- For group membership that changes by date, such as promotions,
  use [Polars partitions](polars-partitions.md).
