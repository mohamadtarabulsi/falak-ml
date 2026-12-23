# Calibrate quantile forecasts on earlier dates

A two-day inventory forecast can have a wider range for weekends than for
weekdays. If the model regularly misses spikes, adjust its two quantiles
using the size of earlier misses. Conformalized quantile regression (CQR)
preserves the model's varying widths when it expands the bands.

## Check coverage on a later block

This example aims for demand to fall below the lower limit on 15% of days
and above the upper limit on 5% of days. The input quantiles are 0.15 and
0.95. Set `level=0.8` for the probability between them and `lower_tail=0.75`
to allocate three quarters of the expected misses to the lower tail.
The adjustment targets total coverage.
Check each tail separately before using the upper endpoint to order stock.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from falak_ml import forecast

dates = pd.date_range("2024-01-01", periods=200)
rng = np.random.default_rng(2026)
mean = np.where(dates.day_of_week >= 5, 150, 80)
data = pd.DataFrame({"ds": dates, "y": rng.poisson(mean)})


def trees(q):
    return GradientBoostingRegressor(
        loss="quantile", alpha=q, n_estimators=20, random_state=7
    )


models = {
    "demand": forecast.quantile_regression(
        (0.15, 0.5, 0.95), estimator_factory=trees
    )
}
history = forecast.probabilistic(data, models, horizon=2, windows=40)
split = history.origin.sort_values().unique()[25]
calibration = history[history.ds < split]
evaluation = history[history.origin >= split]
settings = dict(level=0.8, lower_tail=0.75)
bands = forecast.conformalized_quantiles(calibration, evaluation, **settings)
raw = bands.assign(lower=bands.raw_lower, upper=bands.raw_upper)
for label, rows in [("original", raw), ("adjusted", bands)]:
    report = forecast.interval_diagnostics(rows, by=("horizon",), **settings)
    print(label, report.to_string(index=False), sep="\n")

future = forecast.probabilistic(data, models, horizon=2)
live = forecast.conformalized_quantiles(history, future, **settings)
print(live[["ds", "n_calibration", "correction", "lower", "upper"]])
```

Each lead has 25 earlier forecasts for calibration and 15 later forecasts
for evaluation. In this small example, one miss changes the observed coverage
by about seven percentage points. In the example, coverage on the first
lead stays at 9 of 15 days. On the second lead, coverage increases from
11 to 14 days as the mean width increases from 39 to 48 units. In both
cases, the interval score increases slightly (lower is better).

Compare `n_intervals`, `coverage`,
`below_rate`, `above_rate`, `mean_width` and `interval_score`. When some
adjusted limits are missing, compare both methods on the same subset of
rows with finite limits. Use the same settings for the interval diagnostics,
whose default level is 0.9. For the next live forecast, all 40 historical
origins can supply calibration scores.

## Adjust the two tails separately

For inventory planning, a stockout may be more expensive than excess
stock. Set the lower and upper budgets with `lower_tail` and apply them
separately with `symmetric=False`. The 15% lower budget uses the 85th
percentile rank for `L - y`. The 5% upper budget uses the 95th for `y - U`.
The latter needs at least 19 releases. A missing rank leaves that endpoint
unavailable. A finite adjusted limit that crosses the point forecast is
clipped to the point. The signed corrections show the adjustment before
clipping.

```python
tails = forecast.conformalized_quantiles(
    history, future, symmetric=False, width_floor=1.0, **settings
)
print(tails[["ds", "lower_correction", "upper_correction", "lower", "upper"]])
```

Set `width_floor` to compare relative errors when raw widths differ.
In this example one item is the smallest meaningful unit. Each historical
score is divided by `max(U - L, 1.0)` before ranking. The new forecast's
width, with the same floor, converts the correction back to items. A
relative adjustment of 0.2 adds two items at width 10 and ten items at
width 50. This option also works with a single adjustment. Choose the
floor using earlier data and keep series with unrelated errors separate.

## How the default limits are computed

For base quantiles *L* and *U* and a realized value *y*, record
`max(L - y, y - U)`. Misses have positive scores. An observation well inside
the band has a negative score. At each new origin use the score of rank
`ceil((n + 1) * level)` among *n* eligible releases, counting from one in
ascending order. Subtract that score from the new lower quantile and add
it to the upper quantile. With 25 releases and 80% coverage this selects
the 21st score. See [Romano, Patterson and Candès, Conformalized Quantile
Regression](https://arxiv.org/abs/1905.03222).

- **Inputs** must contain both endpoint probabilities. Extra quantiles must
  be ordered by value. The returned `prediction` is the 0.5 quantile if
  supplied, otherwise the midpoint of the original limits. `raw_lower` and
  `raw_upper` preserve the inputs.
- **Time** is split at the first target origin. Every calibration date must
  be earlier. Only outcomes with `available_at < origin` enter each
  correction. Late releases can enter later corrections. Outcomes in the
  evaluation table never enter the calibration set. For overlapping
  backtest windows, omit any calibration dates at or after the split.
- **Groups** are separate by model, series and lead by default. Pass
  `by=("horizon",)` for series on a comparable scale. Use `by=()` to pool
  all leads and series within each model. A target forecast at two leads
  then contributes twice. Set `window=60` to keep the latest 60 scores per
  group. Release ties are ordered by origin, lead and series ID.
- **Sparse groups** have missing limits if the rank exceeds the available
  sample size. At 80% coverage, four prior releases suffice. Check
  `n_calibration` before relying on the band.
- **Negative corrections** narrow the interval. When the adjusted set
  would be empty, the result contains the original midpoint as a singleton
  and flags `collapsed=True`. Inspect the raw limits and `correction` if
  this happens often.

The finite-sample coverage argument assumes exchangeable scores. Seasonal
changes, rolling refits, correlated series and delayed reporting can break
that assumption. Track coverage over time and by lead. For a point model
with separate lower and upper residual corrections, use
[asymmetric intervals](asymmetric.md).
