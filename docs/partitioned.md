# Demand under matching conditions

A store wants a rolling sales estimate for the type of promotion planned
on each forecast date. Start with a calendar window and keep only matching
rows within it. For example, a 14-day window containing four promotions
averages four sales figures on a promotion day. It does not reach farther
back to find 14 promotions. For the last few matching events regardless
of their age, use [lookup lags](lookup.md).

## Compare a model with and without the feature

This three-day example supplies the promotion schedule in advance. The
third lag is the newest sales observation safe for all three leads.
The forecast horizon also determines when we check publication times.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast import regression, run
from falak_ml.forecast.partitioned import partitioned_lag_features

day = np.arange(103)
promo = day % 5 == 0
sales = pd.DataFrame({
    "unique_id": "north",
    "ds": pd.date_range("2025-01-01", periods=len(day)),
    "y": np.where(day < 100, 40 + day % 7 + 25 * promo, np.nan),
    "offer": np.where(promo, "discount", "ordinary"),
    "known_at": pd.Timestamp("2024-12-01"),
})
features = partitioned_lag_features(
    sales,
    partition_by=["offer"],
    lag_transforms={3: [lt.RollingMean(14, min_samples=2)]},
    lead=3,
)
column = features.columns[-1]
print(features.tail(3))

# Allow a fixed warm-up period for both conditions to occur twice.
table = sales.merge(features, validate="one_to_one").iloc[16:].copy()
assert table[column].notna().all()
# Each estimate was checked just before the decision at ds minus two days.
table["known_at"] = table.ds - pd.Timedelta(2, "D") - pd.Timedelta(1, "ns")
for known in ([], [column]):
    result = run(
        table, {"ridge": regression()}, known=known, horizon=3, windows=5
    )
    print(known, result.leaderboard, result.future)
```

Use this conservative timestamp only for features computed at the
specified lead. If other covariates have later publication times, take
the row-wise maximum. Recompute for longer horizons, publication delays
that require forecasting extra periods, or a different schedule. Keep a
fixed burn-in and a regular calendar. If values remain missing, select a
longer window or supply a fixed fallback plus a missing-value indicator.

## Pool stores or split by region

```python
stores = pd.concat([
    sales.assign(region="west"),
    sales.assign(unique_id="south", region="west", y=sales.y * 2),
])
pooled = partitioned_lag_features(
    stores,
    groupby=["region"],
    partition_by=["offer"],
    lag_transforms={3: [lt.ExpandingMean(), lt.Lag(5)]},
    time_agg="sum",
    lead=3,
)
print(pooled.tail(3))
```

- Omit `groupby` to stay within each series, use `groupby=()` for the
  entire panel, or specify static columns. The time-varying labels in
  `partition_by` must all agree with the target row.
- Without `time_agg`, pooled calculations use every matching observation.
  With `mean`, `sum`, `min`, `max` or `count`, first reduce matched rows
  within each timestamp. Pooled point lags and exponential smoothing
  need that reduction. Exponential smoothing updates only on matches.
- A local rolling window needs one match by default. Pooled windows
  default to their width in observations, or matching timestamps after
  aggregation. Set `min_samples` to change that threshold. It can exceed
  the window width only when several series are pooled without `time_agg`.
  Sample standard deviation requires at least two values.
- Series can start on different dates but must end on the same one.
- All partition keys must be present, with their latest publication in
  `known_at`. An unpublished key could change membership, so it blocks a
  window even when its eventual value does not match. Only matching
  labels need a released `y`. Releases at the decision instant are too late.
  Future dates require explicit rows with blank `y`.
- These are tabular features. Rebuild them when new observations arrive.
  A saved regression expects the resulting columns at prediction time.
