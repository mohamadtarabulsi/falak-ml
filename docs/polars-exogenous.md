# Lag external measurements in Polars

A price published today can help predict demand tomorrow. A revised price
published next week cannot enter that forecast. `transform_exog_polars`
records the latest publication used by each lag or window, so a fitted model
can enforce the release cutoff at training and prediction time.

## Build a two-day plan

The issue time is day 50. Prices for days 48 and 49 are available by then.
A two-day lag and a three-day mean ending two days back can cover both days
50 and 51 without requiring a forecast of the price itself.

```python
import polars as pl

from falak_ml import forecast

prices = pl.DataFrame(
    {
        "ds": range(50),
        "price": [20 + day % 7 for day in range(50)],
        "price_known_at": range(50),
    }
)
features = forecast.transform_exog_polars(
    prices.lazy(),
    lags=[2],
    rolling=[3],
    statistics=["mean"],
    offset=2,
    freq=1,
    horizon=2,
)
known = ["price_lag2", "price_rolling_mean_3"]
demand = pl.DataFrame(
    {"ds": range(50), "y": [30 + (day - 2) % 7 for day in range(50)]}
)
history = features.join(demand, on="ds").sort("ds").drop_nulls()
model = forecast.fit_polars(
    history, known=known, freq=1, horizon=2, lags=[1, 7]
)
future = features.filter(pl.col("ds") >= 50)
assert future["known_at"].to_list() == [48, 49]
predictions = model.predict(future)
assert predictions["ds"].to_list() == [50, 51]
print(predictions)
```

Join on both `unique_id` and `ds` for a panel. The example drops only the
initial rows that lack sufficient history. Preserve all later dates to keep
the calendar contiguous.

## Choose the inputs and cutoffs

- Pass a Polars or pandas table, LazyFrame, CSV or Parquet path. Lazy input is
  collected once. Supply `ds`, optional `unique_id` and one or more complete
  numeric measurements. Keep `y` and `available_at` in the target table.
- Use a shared regular calendar. Set `freq` to a fixed UTC step such as
  `"D"`, `"6h"` or `"15min"`, or use a positive integer for tick data.
  Returned IDs are strings. The default single series is named `series`.
- Set `known_at` for a common publication time. A column such as
  `price_known_at` overrides it for that measurement. The default is `ds`.
  Each row represents one measurement per series and date. Keep revisions
  outside this table and join the version you need with
  [`join_published`](published-data.md) before transforming.
- Use `rolling`, `seasonal`, `expanding`, `ewm`, `statistics` and `quantiles`
  as in [the pandas transformer](forecast-exogenous.md). Point lags come
  from `lags`. The `offset` applies to windows and smoothing, in seasonal
  cycles for a seasonal window and in calendar steps otherwise.
- The output includes each feature and its `<feature>_known_at`. The shared
  `known_at` is the latest of those timestamps, or null if any feature is
  missing. When selecting fewer features, recompute the maximum over just
  their publication columns after checking all selected inputs exist.
- At each issue time, require `known_at < origin`. Equality is too late.
  Generated values carry the actual release time even when delayed.
  Extending the grid by `horizon` cannot reach beyond the shortest feature
  delay. A valid extension can still be unavailable because of late inputs.

## Use several lags in one call

The same [per-lag transform map](forecast-exogenous.md#choose-a-different-transform-for-each-lag)
works with eager and lazy Polars frames. A shared scan over NumPy arrays
computes the mapped features. Release times retain the original integer
or timestamp precision.

```python
from falak_ml.forecast import lag_transforms as lt

per_lag = forecast.transform_exog_polars(
    prices.lazy(),
    lags=(),
    lag_transforms={
        2: [lt.RollingMean(3)],
        7: [lt.ExpandingMean()],
    },
    freq=1,
    horizon=2,
)
recent = "price_rolling_mean_lag2_window_size3"
assert per_lag[recent][-1] == prices["price"].tail(3).mean()
assert per_lag["known_at"][-1] == 49
```

An empty `lags` tuple leaves out the default lag one. A two-day extension
requires every input lag to be at least two, including those inside
`Combine` and after applying an `Offset`.
