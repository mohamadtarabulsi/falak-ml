# Build lag features for your own model

Use `forecast.lag_features` to turn one or more regular time series into a
training table and one prediction row per series. Falak computes all series
together with NumPy and pandas. Install the forecasting extra with
`pip install "falak-ml[forecast]"`.

## Predict the next day's rentals

```python
import pandas as pd
from sklearn.linear_model import Ridge

from falak_ml import forecast

data = pd.DataFrame({
    "unique_id": "central",
    "ds": pd.date_range("2025-01-01", periods=70),
    "y": [80 + i // 7 + 20 * (i % 7 >= 5) for i in range(70)],
})
features = forecast.lag_features(
    data,
    lags=(1, 7, 14),
    rolling=(7, 28),
    expanding=True,
    ewm=0.3,
)
panel = forecast.prepare(data)
labels = panel.frame
published = labels.loc[labels.available_at < panel.next_date]
keys = ["unique_id", "ds"]
inputs = [name for name in features if name not in keys]
train = features.merge(
    published[keys + ["y"]], on=keys, validate="one_to_one"
).dropna(subset=inputs)
upcoming = features.loc[features.ds == panel.next_date].copy()
if upcoming[inputs].isna().any().any():
    raise ValueError("A required observation is still missing")

model = Ridge().fit(train[inputs], train.y)
upcoming["prediction"] = model.predict(upcoming[inputs])
print(upcoming[keys + ["prediction"]])
```

Replace `data` with a DataFrame or a UTF-8 CSV path. Provide `ds` and `y`,
plus `unique_id` for multiple series. Set the same `freq` in both calls for
other frequencies, for example `freq="h"` for hourly data. If `ds` counts
steps such as machine cycles, pass the distance between two rows, for example
`freq=1`. The output uses string IDs and UTC times without a timezone. Join
by both keys because Falak sorts the rows.

A series may not skip a date, but series can start and end on different
dates. Lags of a new product begin at its own first sale. A product that
stopped early gets its last row on the first date after its last value, so
filter on `ds` if you only want rows for the newest date.

## What each feature knows

For a prediction at time `t`, only earlier observations with
`available_at < t` count. Include `available_at` if publication can be delayed.
Otherwise Falak assumes each label arrives one nanosecond before the next
period. A reading published exactly at noon cannot enter a noon forecast.

| Setting | Columns | Inputs at time `t` |
| --- | --- | --- |
| `lags=(1, 7, 14)` (default) | `lag1`, `lag7`, `lag14` | Values exactly 1, 7 and 14 periods ago |
| `rolling=(7,)` | `rolling_mean_7`, `rolling_std_7` | Mean and sample standard deviation over the previous 7 periods |
| `expanding=True` | `expanding_mean` | Mean of every prior observation |
| `ewm=0.3` | `ewm_mean` | Recursive average initialized at the first observation, then 30% new value and 70% previous average |

Every feature stays `NaN` until all observations it requires have arrived.
A late label can leave `lag1` missing even when `lag7` is available. Choose
longer offsets for persistently delayed series. Backfilling with later rows
would leak future observations.

By default, each series ends with the first timestamp after its last labeled
period. Pass an observed timestamp such as `origin="2025-02-20"` to stop
earlier. Use that same cutoff to filter training labels. Each row represents
a separate one-step decision. For a seven-day forecast issued on Monday,
Tuesday's actuals cannot feed Wednesday's prediction. Use
`forecast.compare` for fixed-origin multi-step backtests.

## Compare this week's average with last week's

Use `lag_transforms` when different statistics need different offsets or you
want to combine two features. Each mapping key is the age of the newest
observation in **periods**. On a daily grid, the following difference uses
days 1–7 ago minus days 8–14 ago.

```python
import operator

from falak_ml.forecast import lag_transforms as lt

week = lt.RollingMean(7)
change = lt.Combine(week, lt.Offset(week, 7), operator.sub)
features = forecast.lag_features(
    data,
    lags=(),
    lag_transforms={
        1: [week, change, lt.ExponentiallyWeightedMean(0.25)],
        7: [lt.SeasonalRollingMean(7, 4), lt.SeasonalExpandingMean(7)],
    },
)
print(features.tail(1).T)
```

The first mean is `rolling_mean_lag1_window_size7`. The difference includes
both input names joined with `_sub_`. Only requested outputs appear. Set
`lags=()` to omit the default point lags.

* Use `RollingMean(window_size, min_samples=None)` for consecutive periods.
  Set `min_samples` for a shorter initial window. A late publication still
  blocks the entire window. `ExpandingMean()` uses all earlier observations
  through the specified lag.
* `SeasonalRollingMean(7, 4)` at lag 7 selects days 7, 14, 21 and 28 ago.
  At lag 1 it selects days 1, 8, 15 and 22 ago. `SeasonalExpandingMean(7)`
  continues back to the start of that weekday's history.
* Replace `Mean` in any of those four names with `Min`, `Max`, `Sum`, `Std`
  (sample standard deviation) or `Quantile`. For quantiles, put the
  probability first, as in `lt.RollingQuantile(0.9, 14)`. Use
  `lt.ExponentiallyWeightedMean(alpha)` for recursive smoothing.
* `lt.Offset(transform, n)` adds a signed number of periods to the lag. Every
  resulting lag must be positive. `lt.Lag(2)` selects an absolute point lag
  regardless of the mapping key. An enclosing offset also shifts that point.
* `lt.Combine(left, right, operator.sub)` works element by element. Other
  supported operations are `operator.add`, `mul` and `truediv`, and NumPy
  `add`, `subtract`, `multiply`, `divide`, `minimum` and `maximum`. Division
  by zero returns `NaN`. Numeric overflow in an available feature raises a
  `ValueError`.

The [MLForecast lag transform API](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/lag_transforms.py)
inspired these names and arguments. Import the transforms from Falak. The
optional comparison test checks 20 local calculations against MLForecast.
Falak adds release checks and shares window calculations across offsets
when they have the same usable inputs.

## Add regional and whole-panel lags

Pass `groups` to put lags of a region, of all series or of matching
promotions beside a series' own lags. Each `LagGroup` describes one pool.
One call returns all of them in one table with the keys `unique_id` and `ds`.

```python
days = pd.date_range("2025-01-01", periods=42)
shops = pd.concat(
    pd.DataFrame({
        "unique_id": f"{region}{shop}",
        "ds": days,
        "region": region,
        "promo": (days.day + shop) % 5 == 0,
        "known_at": pd.Timestamp("2024-12-01"),
        "y": 50.0 + 10 * shop + days.day_of_week,
    })
    for region in ("north", "south")
    for shop in range(3)
)
week = {1: [lt.RollingSum(7)]}
table = forecast.lag_features(
    shops,
    lags=(1, 7),
    lag_transforms=week,
    groups=[
        forecast.LagGroup(week, groupby=["region"], time_agg="sum"),
        forecast.LagGroup(week, groupby=(), time_agg="sum"),
        forecast.LagGroup(week, partition_by=["promo"]),
    ],
)
own = table["rolling_sum_lag1_window_size7"]
total = table["groupby_region_rolling_sum_lag1_window_size7_time_aggsum"]
table["share"] = own / total
print(table.tail(3).T)
```

`share` is each shop's part of last week's regional sales. `lt.Combine` works
inside one pool, so divide columns of two pools yourself. The rules for each
pool are in [shared lags](lag-groups.md) and
[matching conditions](partitioned.md). Matching needs `known_at` and the
labels of the date itself. The next date has no labels yet, so its matching
lags stay `NaN` until you add future rows with a blank `y`.

## Parallel calculations

Falak computes point lags by slicing a series-by-time array. Rolling,
expanding and exponential statistics use pandas' compiled window operations.
Release checks use integer positions in the shared calendar to preserve
nanosecond precision. Set `num_threads=2` to run independent feature
calculations concurrently. The default uses one thread. Time both settings
on your own panel because extra workers cost memory and can take longer.

To reproduce a local comparison, run `python benchmarks/lag_features.py`
from the repository root after installing `pip install "falak-ml[forecast]"`.
It checks all nine features against a per-series pandas loop on 128 series
of 1,024 days, including the extra prediction row. It then prints median
wall-clock times over five calls per method. The reference uses a sorted
panel with no delays. Falak also validates and sorts the input on each call.
