# Compare forecasts when some leads matter more

Use `forecast.evaluate` to compare point predictions, quantiles and sample
paths on the same dates. For example, a shop might place tomorrow's order
using a two-day forecast. With `horizon_weight=(1, 3)`, the second day gets
three times the weight of the first.

Run this example from the repository root.

```python
from falak_ml import forecast

data = "examples/daily.csv"
points = forecast.backtest(
    data, {"weekly": forecast.seasonal(7)}, horizon=2, windows=4, level=None
)
quantiles = forecast.probabilistic(
    data,
    {"trees": forecast.quantile_regression(lags=(1, 7, 14))},
    horizon=2,
    windows=4,
)
table = forecast.evaluate(
    points,
    quantiles,
    horizon_weight=(1, 3),
    history=data,
    seasonal_period=7,
)
print(table[["model", "n", "mae", "wape", "direction_accuracy", "mase", "wql"]])
```

Each model gets one row. Pass `by=("unique_id",)` for each shop or
`by=("unique_id", "horizon")` for each shop and lead. Models need distinct
names across frames and the same series, origins, consecutive leads, dates,
outcomes, publication times and direction references. A forecast issued
twice for the same target at two different origins counts twice.

Weights default to one per lead. Supply one finite nonnegative number per
lead with at least one positive weight. Zero excludes that lead from all
scores and counts after checking the grid. Multiplying every weight by the
same positive constant leaves the scores unchanged.

## Read the results

Consider a series with three past observations of 2, 3 and 6 units. The
forecast origin comes after all three are available.

| Lead | Weight | Actual | 25th percentile | Median | 75th percentile |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 8 | 2 | 4 | 10 |
| 2 | 3 | 12 | 8 | 10 | 14 |

- **Value.** The median's absolute errors are 4 and 2. Weighted MAE is
  `(4 + 3 × 2) / 4 = 2.5` units. WAPE is the weighted absolute error divided
  by weighted absolute demand, `10 / (8 + 3 × 12) = 0.2273`, or 22.73%.
  Bias averages prediction minus actual. RMSE takes the square root of mean
  squared error. RMSLE does the same after applying `log(1 + x)` to prediction
  and actual. sMAPE reports percentages from 0 to 200 with two zeros scoring 0.
- **Direction.** Both outcomes rise relative to the last available value of
  6. The first prediction falls and the second rises. One of two calls is
  wrong. The unweighted counts are `n_misses=1` and `n=2`. The weighted miss
  rate is 0.25 and direction accuracy is 0.75. Unchanged is a third direction.
- **Quantiles.** For each probability `q`, charge `q × error` for an
  underprediction and `(1 − q) × |error|` for an overprediction. Twice the
  mean over quantiles gives losses of 8/3 and 5/3. The weighted mean of those
  losses is `mql = 23/12`. Divide by weighted mean absolute demand of 11 for
  `wql = 23/132`. A single median gives the same WQL as WAPE.
- **Seasonal scaling.** With a one-step season, historical changes are 1
  and 3. Mean absolute change is 2. Dividing each absolute error and quantile
  loss by 2 before averaging yields `mase = 1.25` and `sql = 23/24`.
  Historical mean squared change is 5, so `rmsse = sqrt(7/5)`.

Quantile frames must share probabilities including 0.5. Samples are converted
to the same probabilities by linear interpolation, defaulting to 0.1, 0.5
and 0.9 without a quantile frame. Both use the median for value and direction.
Point-only models have no MQL, WQL or SQL. For scores at each probability
or CRPS from samples, use `forecast.distribution_scores`.

## Scaling across series and origins

WAPE and WQL pool volume across the group. Two series with absolute errors
of 2 each and demand of 10 and 90 give WAPE of `4/100 = 4%`. Averaging their
separate WAPEs instead gives about 11.1%. For scaled metrics each row uses
its own series and origin before weighting. With equal lead weights each
series contributes equally to that average.

Supply the source panel as `history` to compute MASE, RMSSE and SQL. Set
`freq` to the original data frequency and `seasonal_period` to the seasonal
lag in steps. Include `available_at` for delayed releases. At each origin,
only the common consecutive prefix released **strictly before** that origin
is used. A gap in one series stops the prefix for every series. Scaling uses
the full available prefix even for models fitted with a shorter lookback.

An all-zero absolute demand denominator makes WAPE and WQL undefined.
Any negative prediction or actual makes RMSLE undefined. A series with no
seasonal pairs or zero seasonal variation has no valid seasonal scale.
`n_unscaled` counts affected rows. Even one such row makes the group's
scaled metrics undefined so that difficult periods are never silently
dropped. Undefined scores appear as `NaN`.

The quantile normalization follows the [AutoGluon time series evaluation
metrics](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-metrics.html).
Falak reports positive losses to minimize and recomputes scales at each origin.
