# Choose metrics for the decision

A small average error can hide a persistent shortage at one store. A
forecast can also get the daily ranges right and the total order wrong.
The examples below show how to check both problems.

## Compare pooled and per-store results

```python
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-04", periods=2)
east = pd.DataFrame(
    {
        "unique_id": "east",
        "origin": dates[0],
        "ds": dates,
        "available_at": dates,
        "horizon": [1, 2],
        "reference": 0,
        "actual": [2, 6],
        "prediction": [3, 4],
        "model": "base",
    }
)
west = east.assign(unique_id="west", actual=[8, 12], prediction=[7, 14])
points = pd.concat([east, west], ignore_index=True)
pooled = forecast.evaluate(points, extended=True)
stores = forecast.evaluate(points, extended=True, by=("unique_id",))
equal = forecast.evaluate(points, extended=True, series_average=True)
print(stores[["unique_id", "mae", "bias", "maeb", "wapeb"]])
assert pooled.loc[0, "maeb"] == 1.5
assert equal.loc[0, "maeb"] == 2
```

Both stores have an MAE of 1.5 units. East sells half a unit more than
predicted on average and west sells half a unit less. Pooling cancels
these biases. With `series_average=True`, each store incurs its own
penalty before averaging. Use this option when each store orders separately.
A missing metric at any store makes its average undefined. Counts still add.

The following columns appear with `extended=True`. Means use any supplied
[horizon weights](evaluation.md). The range is the maximum actual value
minus the minimum within the scored group. A zero denominator gives `NaN`.

| Column | Calculation |
| --- | --- |
| `mse` | Mean squared error |
| `msse` | Squared RMSSE, available with history |
| `maeb` | MAE plus absolute bias |
| `wapeb` | MAEB divided by mean absolute actual value, as a ratio |
| `mape` | Mean absolute percentage error, undefined if any actual is zero |
| `ope` | Absolute bias as a percentage of the absolute mean actual value |
| `cv` | RMSE as a percentage of the mean actual value, requiring a positive mean |
| `marre` | MAE as a percentage of the range |
| `r2` | One minus MSE divided by the variance of the actuals |
| `autc` | Mean of `max(0, 1 − 2 × absolute error / range)` |

AUTC integrates the fraction of forecasts within tolerance as the tolerance
increases from zero to half the range. It reaches one for perfect forecasts
on a series with nonzero range. See [Darts metrics](https://unit8co.github.io/darts/generated_api/darts.metrics.metrics.html)
for the tolerance and cumulative risk definitions and
[AutoGluon metrics](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-metrics.html)
for bias penalties.

## Score intervals and the total order

Each sample ID represents one possible path through both days. In the
first model, a quiet first day goes with a busy second day. In the second,
both days move together.

```python
steady = pd.concat(
    [
        east.assign(sample=0, prediction=[0, 8]),
        east.assign(sample=1, prediction=[4, 4]),
    ],
    ignore_index=True,
)
variable = steady.assign(model="variable", prediction=[0, 4, 4, 8])
paths = pd.concat([steady, variable], ignore_index=True)
daily = forecast.distribution_diagnostics(paths, levels=(0.5, 0.8))
print(daily[["model", "level", "coverage", "mean_width", "interval_score"]])
orders = forecast.quantile_risk(paths, quantiles=(0.75,))
print(orders[["model", "actual_total", "prediction_total", "quantile_risk"]])
assert orders.set_index("model")["quantile_risk"].to_dict() == {
    "base": 0.0,
    "variable": 0.125,
}
```

Both models give the same daily intervals. The first model always predicts
eight units in total. The second gives totals of four and twelve. Its
linearly interpolated 75th percentile is ten. The observed total is eight,
so the risk is `2 × (1 − 0.75) × (10 − 8) / 8 = 0.125`.

- `distribution_diagnostics` accepts sample paths or explicit quantiles at
  the two endpoints for each central coverage level. Group by series, lead,
  origin or target date with `by`. Coverage includes both endpoints. The
  interval score adds a penalty for missed observations to the width.
  Nonconformity averages the signed distance to the nearest boundary,
  negative inside the interval and positive outside.
- `quantile_risk` sums each path before calculating quantiles. It divides
  twice the pinball loss by the **absolute** observed total, including for
  negative totals. A zero total gives `NaN`. Leads must run from one through
  the last lead with increasing dates starting at the origin. The score
  becomes available when the final outstanding observation is published.
  Keep sample IDs aligned across dates. Marginal quantiles alone cannot
  recover the distribution of the total.

## Find the classes a model misses

```python
labels = pd.DataFrame(
    {
        "model": "tree",
        "actual": ["quiet", "quiet", "busy"],
        "prediction": ["quiet", "busy", "busy"],
        "prob_quiet": [0.7, 0.3, 0.2],
        "prob_busy": [0.3, 0.7, 0.8],
    }
)
report = forecast.class_report(labels)
print(report[["label", "support", "precision", "recall", "f1"]])
pairs = forecast.confusion_matrix(labels)
print(pairs.pivot(index="actual", columns="prediction", values="n"))
assert report.set_index("label").loc["quiet", "recall"] == 0.5
```

The model catches the busy day but misses one of two quiet days. Both
functions accept [classification backtests](classification.md) and retain
all labels from the probability columns, including labels absent in a
group. Precision, recall and F1 are undefined when their denominators are
zero. Group by series, origin or horizon to isolate problems.
