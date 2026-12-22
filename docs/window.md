# Trailing windows on components

Use `window_transform` to turn observed targets or simulated paths into new
series. Each calculation stays within one component and one draw. For
a table of predictors aligned to a regression target, use `lag_features`.

## Smooth one region and keep another

```python
import pandas as pd

from falak_ml.forecast import WindowTransform, window_transform
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.components import Components

dates = pd.date_range("2025-04-01", periods=6, freq="D")
sales = Components(
    [[4, 9], [6, 8], [8, 7], [10, 6], [12, 5], [14, 4]],
    dates=dates,
    components=["west", "east"],
    available_at=[[date, date] for date in dates],
)
regional = window_transform(
    sales,
    WindowTransform("avg", lt.RollingMean(2), components=["west"]),
    WindowTransform("trend", lt.ExponentiallyWeightedMean(0.5), ["west"]),
    keep="others",
    as_of="2025-04-06T00:00:00Z",
)
assert regional.components == ("east", "west__avg", "west__trend")
assert regional.to_array()[:, 1, 0].tolist() == [5, 7, 9]

smoothed = window_transform(
    regional,
    WindowTransform("peak", lt.ExpandingMax(), ["west__avg"]),
)
assert smoothed.to_array().ravel().tolist() == [5, 7]
```

The first two dates supply the initial mean. The first output is April 3,
when the mean of April 1 and April 2 is 5. The cutoff excludes April 6.
All requests in a call read the same input. Pass results into another call
to chain operations, as with the expanding maximum above.

## Choose the inputs

* `window_transform` accepts `Components` or a prepared `Panel`. For a panel
  it uses observed `y` rows only, excluding covariates and future dates.
* Each `WindowTransform(name, transform, components=None, lag=1)` defaults
  to all IDs. Output labels use `id__name` in request and selection order.
  Static attributes follow the source ID. Output labels must be unique.
* `keep="none"` returns just the derived series. `"others"` prepends the
  unselected originals. `"all"` prepends all originals, in input order.
  Original values are contemporaneous. Avoid using them as lagged inputs.
* Lags count rows even on an irregular index. Every effective lag must be
  positive. A lag of 2 ends each window two rows before the output.
  `lt.Lag(k)` uses its own lag. `lt.Offset` shifts the underlying expression.
  Use `lt.Combine` for arithmetic, for example
  `lt.Combine(lt.Lag(1), lt.Lag(8), operator.sub)` with Python's
  `operator` module for week-over-week changes on daily data.
* Rolling windows require the full width unless you set `min_samples`.
  Sample standard deviation always requires two observations.
  `lt.SeasonalRollingMean(7, 3)` with lag 7 reads lags 7, 14 and 21.
  `lt.ExponentiallyWeightedMean(alpha)` uses the first observation as the
  initial mean and gives each new value weight `alpha`. All outputs start
  together after the longest warmup. Undefined ratios raise `ValueError`.

## Respect publication times

If the input records `available_at`, each derived row is released at the
later of its own date and the last publication of any contributing value.
For example, a late Tuesday result delays both Wednesday's and Thursday's
two-row means. It drops out of Friday's mean. The release date for each
retained original is unchanged.

Without `as_of` the output includes all historical values. Use their
release timestamps when building time-ordered features. For a single
forecast origin, set `as_of` to its UTC cutoff. This requires publication
times. It stops the entire output before the first date on which any
returned value is still missing at the cutoff, including exact ties.
An empty prefix raises `ValueError`. Applying a cutoff to a later step in
a chain cannot retroactively limit what an earlier step computed.
