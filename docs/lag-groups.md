# Build features from several series

A store's sales across all products can help predict sales for one product.
Use `grouped_lag_features` to pool series within a store, or omit `groupby`
to pool the entire panel. Run `python -m pip install "falak-ml[forecast]"`.

```python
import pandas as pd

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.lag_group import grouped_lag_features

sales = pd.DataFrame({
    "unique_id": ["rice"] * 4 + ["pasta"] * 4,
    "store": "east",
    "ds": list(pd.date_range("2025-01-01", periods=4)) * 2,
    "y": [3, 2, 6, 4, 5, 4, 7, 9],
})
features = grouped_lag_features(
    sales,
    groupby=["store"],
    time_agg="sum",
    lag_transforms={1: [lt.Lag(1), lt.RollingMean(2)]},
)
print(features.groupby("unique_id").tail(1))
```

Both products have the same values on January 5. The previous day's total
was 13 and the mean over the previous two days was also 13. The output
includes the next period by default. Use `origin` to end at an earlier
decision. To get these columns beside a product's own lags in one call, pass
the same settings as `groups` to
[lag_features](lags.md#add-regional-and-whole-panel-lags).

## Choose the observation unit

- With `time_agg`, combine all members at a timestamp first. Choose `sum`,
  `mean`, `min`, `max` or `count`. A rolling window of two then includes
  two timestamps. Point lags and exponential smoothing need this setting.
- Omit `time_agg` to keep every sale. For the example above, the last
  two days contain four observations, 6, 7, 4 and 9. Their mean is 6.5.
  Quantiles and sample standard deviations use all four observations.
  Window length counts timestamps, while `min_samples` counts observations.
  Its default equals the window length, so two products on day one
  suffice for a first two-day rolling mean on day two. To wait for both
  days of both products, set `min_samples=4`.

Use a gap-free calendar. Series can start on different dates. Each date
then pools the members that have started. All series must end on the same
date, because the next row needs a value from every member. For a
discontinued series, add rows with zero first or remove it. Each group
column must have a nonempty string, integer or true/false label that
stays constant per series. Set `available_at` to each target's publication
time when there is a delay. Every member of every included timestamp must
have been published **strictly before** the feature's `ds`. An unfinished
window returns NaN for the entire group, including for `count`. Other groups
are unaffected. For training, also filter the target labels by their own
publication times.

The [MLForecast pooled transforms](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/lag_transforms.py)
use similar names. Falak sets the grouping and timestamp aggregation once
per function call and supports static groups only. The comparison tests
cover ordinary published panels and do not require MLForecast at runtime.
