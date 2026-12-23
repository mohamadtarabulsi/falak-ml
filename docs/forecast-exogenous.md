# Lag a covariate and keep its publication time

Suppose you predict orders two days ahead using traffic counts. A count
for Tuesday becomes available at 18:00 UTC on Tuesday. At midnight on
Wednesday, Tuesday's count can help predict both Wednesday and Thursday.
Wednesday's count is still unknown. A two-day lag works for both leads.

Run `python -m pip install "falak-ml[forecast]"`. The example needs no
external forecasting library or network connection.

## Forecast two days of orders

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=60)
traffic = pd.DataFrame({
    "ds": dates,
    "visits": 500 + np.arange(60) + 80 * (dates.day_of_week < 5),
    "known_at": dates + pd.Timedelta(18, "h"),
})
orders = pd.DataFrame({
    "unique_id": "series",
    "ds": dates,
    "y": 30 + np.arange(60) // 4 + 5 * (dates.day_of_week < 5),
})

features = forecast.transform_exog(
    traffic,
    lags=(2,),
    rolling=(7,),
    statistics=("mean",),
    offset=2,
    horizon=2,
)
known = ["visits_lag2", "visits_rolling_mean_7"]
ready = features.dropna(subset=["known_at"])
data = ready.merge(
    orders, how="left", on=["unique_id", "ds"], validate="one_to_one"
)
result = forecast.run(
    data,
    {"ridge": forecast.regression()},
    known=known,
    horizon=2,
    windows=5,
)
print(result.future[["model", "ds", "prediction"]])
```

The first eight rows lack a full week ending two days earlier. Remove those
rows before joining the labels. The left join keeps March 2 and 3 for live
prediction with empty `y`. On March 3, `visits_lag2` uses the March 1 count.
Its `visits_lag2_known_at` is March 1 at 18:00 UTC, before the March 2
forecast origin.

## Supply your own data

Pass a pandas DataFrame of numeric covariates, `ds` and optional `unique_id`.
Keep `y` and its `available_at` with the labels for the join. Each ID needs
the same regular calendar. Set `freq` in both calls for a different cadence.
Falak sorts the rows, uses string IDs, and converts timestamps to UTC without
a timezone. A single series defaults to the ID `series`. You can also pass a
numeric pandas Series with a DatetimeIndex, such as
`forecast.transform_exog(traffic.set_index("ds").visits)`, if the value
is already public at the timestamp on its index.

- Set `known_at` for a release time shared by the input columns. A column
  such as `visits_known_at` overrides it for that input. Without either,
  Falak assumes the value is public at `ds`. Use actual publication times.
- `lags`, `rolling`, `seasonal`, `expanding`, `ewm`, `statistics`, `quantiles`
  and `offset` follow [the lag feature definitions](lags.md). The default
  is a single one-period lag. Use `lags=()` for windows alone.
- `horizon` defaults to zero additional rows. For each extra period, every
  requested feature must still depend only on supplied measurements.
  Increase the lag and window offset for longer horizons, or supply future
  covariates already known in advance and leave `horizon=0`.
- Each derived feature has a matching `_known_at` column. For a window this
  is the latest publication among all its inputs, even if they arrived out
  of order. The output `known_at` is the maximum for all derived features
  in the row. Incomplete features have `NaN` values and `NaT` release times.

The table shows late values as well. For a model outside Falak, require
`known_at < origin` on **every** row used for training or prediction. For
multiple leads, compare to the shared origin, which can be earlier than
the row's `ds`. Falak checks this when you pass the derived column names
as `known` to [forecast.run](forecast-panel.md). Treat missing or late rows
within the forecast span as unavailable. Dropping them can leave calendar
gaps or change which dates are being evaluated.

## Moving from MLForecast

The implementation adapts the per-covariate naming and assembly loop from
[MLForecast 1.1.0 transform_exog](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/feature_engineering.py#L15-L69).
Falak uses its own numeric window calculations and returns keys, derived
features and release times. It omits the original measurements.
`visits_lag2` keeps its name. The equivalent of a three-period rolling
mean at lag one is `rolling=(3,), statistics=("mean",), offset=1` and
produces `visits_rolling_mean_3`.

## Choose a different transform for each lag

Use `lag_transforms` for a recent average ending two days back and a
longer baseline ending a week back. Set `lags=()` to omit the default
lag one. Each map key supplies its own lag in steps, independent of the
shared `offset` for the simpler window options.

```python
from falak_ml.forecast import lag_transforms as lt

per_lag = forecast.transform_exog(
    traffic,
    lags=(),
    lag_transforms={
        2: [lt.RollingMean(3, min_samples=2)],
        7: [lt.ExpandingMean()],
    },
    horizon=2,
)
recent = "visits_rolling_mean_lag2_window_size3_min_samples2"
assert per_lag.iloc[-1][recent] == traffic.visits.tail(3).mean()
assert per_lag.known_at.iloc[-1] == traffic.known_at.iloc[-1]
```

Seasonal, exponentially weighted and expanding transforms also work.
`Offset` changes the effective lag. `Combine` takes the later release
of its two operands. For both operations the shortest effective input lag
limits how far you can extend the grid. A missing operand or division by
zero leaves both the feature and its publication time missing.
