# Grouped features with Polars

Run `python -m pip install "falak-ml[columnar]"`. Use
`polars_features` to build one-step inputs for each series in a Polars
DataFrame or LazyFrame. For example, a store can use both the last week of
sales and the four previous matching weekdays to forecast tomorrow.

```python
from datetime import date

import polars as pl

from falak_ml.forecast import polars_features

dates = pl.date_range(date(2025, 1, 1), date(2025, 2, 4), eager=True)
sales = pl.DataFrame(
    {
        "unique_id": ["north"] * 35 + ["south"] * 35,
        "ds": pl.concat([dates, dates]).cast(pl.Datetime("ns")),
        "y": list(range(35)) + list(range(100, 135)),
    }
)
features = polars_features(
    sales.lazy(),
    lags=(1, 7),
    rolling=(7,),
    seasonal=((7, 4),),
    expanding=True,
    ewm=0.3,
)
tomorrow = features.filter(pl.col("ds") == pl.col("ds").max())
print(
    tomorrow.select("unique_id", "lag1", "rolling_mean_7", "seasonal_mean_7_4")
)
training = features.join(sales, on=["unique_id", "ds"]).drop_nulls()
```

For north, the most recent sale is 34, the seven-day mean is 31 and the
matching weekday mean is 17.5. The final row of each series represents
February 5. The inner join attaches observed targets and removes those
prediction rows. If targets arrive late, also restrict training labels to
those released before the fit time.

## Choose the observations

* `lags=(1, 7)` selects the previous observation and one a week ago on a
  daily grid. Set `lags=()` to request windows alone.
* `rolling=(7,)` uses the preceding seven observations. `seasonal=((7, 4),)`
  uses the values 7, 14, 21 and 28 periods ago. Both return the mean and
  sample standard deviation by default.
* `expanding=True` computes the mean over the entire earlier history.
  `ewm=0.3` starts at the first value and then gives each new value 30%
  weight and the preceding smoothed value 70%.
* `statistics=("min", "max", "sum", "mean", "std")` selects statistics
  for all rolling, seasonal and expanding windows. Add
  `quantiles=(0.1, 0.5)` for linearly interpolated quantiles such as
  `rolling_q0.5_7`. Use `statistics=()` with quantiles for quantiles alone.
* `offset=2` ends rolling windows, expanding windows and smoothing two
  periods ago. Seasonal windows end two cycles ago, so the four weekly
  lags become 14, 21, 28 and 35. Explicit point lags stay unchanged.

## Compare stores and weeks

Use `lag_transforms` for each store’s own history and
`group_lag_transforms` for the history of a regional total. The example
subtracts the previous week's average from the most recent week's average
and adds yesterday's sales across stores in the same region.

```python
import operator

from falak_ml.forecast import lag_transforms as lt

regional = sales.with_columns(region=pl.lit("east"))
week = lt.RollingMean(7)
change = lt.Combine(week, lt.Offset(week, 7), operator.sub)
options = {
    "lags": (),
    "lag_transforms": {1: [change]},
    "group_lag_transforms": {1: [lt.Lag(1)]},
    "groupby": ("region",),
    "time_agg": "sum",
}
table = polars_features(regional.lazy(), **options)
tomorrow = table.filter(pl.col("ds") == pl.col("ds").max())
assert tomorrow[:, 2:].rows() == [(7.0, 168.0), (7.0, 168.0)]
```

Use the same `options` with [fit_polars and polars_run](polars-run.md)
or [polars_cv](polars-cv.md). Transform keys count periods before the
forecast origin. `Offset` adds periods to the key. A zero denominator in
a ratio produces a null feature. See [lag transforms](lags.md)
for more combinations.

Group columns must contain constant, nonempty string, integer or true/false
labels per series on observed rows. Omit `groupby` to pool the entire panel.
At each timestamp, `time_agg` computes the sum, mean, min, max or count
before applying the shared transform. Every member waits for the last
release in its group, even for a count.

## Timing and input types

Provide numeric `y` values and a common, gap-free `ds` calendar. Use
`freq="h"` for hourly data or `freq="MS"` for month starts. A missing
`unique_id` means one series called `series`. Series may share a trailing
block of missing targets. Prefer typed dates or timestamps over ISO strings.
The result is sorted by string ID and UTC timestamps without timezone
metadata at nanosecond precision.

A feature at time `t` is null until it has sufficient history and **every**
required label has `available_at < t`. If omitted, `available_at` defaults
to `ds`. Set `origin="2025-01-31"` to stop at that timestamp, inclusive.
When fitting a multi-step forecaster, recompute features at each issuance
time. Later rows may include actuals released after an earlier issuance.

A lazy scan such as `pl.scan_parquet("sales.parquet")` collects only the
required columns for validation. The panel and result must fit in memory.
Polars computes the windows, including expanding quantiles. Combinations
use NumPy arithmetic on the resulting columns. For pandas output, use
`lag_features` for local windows and `grouped_lag_features` for shared
windows.
