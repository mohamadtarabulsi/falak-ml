# Combine point and quantile forecasts

When several models make similar mistakes, a weighted average can still miss
in the same direction. `forecast.stack` learns a correction from historical
forecasts. For a prediction range, `forecast.quantile_ensemble` combines
matching quantiles by minimizing pinball loss. Both evaluate the ensemble
on earlier forecast dates before returning its next predictions.

## Learn a point correction

Install the `forecast` extra and run this example from the repository root.
The two runs can come from separate experiments on the same data and dates.

```python
from falak_ml import forecast

data = "examples/daily.csv"
baselines = {"last": forecast.seasonal(1), "weekly": forecast.seasonal(7)}
models = {"ridge": forecast.model("ridge", strategy="direct")}
first = forecast.run(data, baselines, horizon=2, windows=12, level=None)
second = forecast.run(data, models, horizon=2, windows=12, level=None)

result = forecast.stack(first, second)
print(result.leaderboard[["model", "mae", "direction_accuracy", "score"]])
print(result.fits[result.fits.origin == result.cutoff])
```

In the bundled example, ridge alone made the smallest mean absolute error
(3.19), ahead of the stack (3.71), weekly repetition (4.23) and the last
observation (9.96). All four were scored on the same 48 target rows,
including the stack's first four origins with equal weights. Compare scores
before deciding which model to deploy.

For each forecast row, the inputs are the candidate predictions minus the
last released observation. The response is the observed value minus the
candidates' arithmetic mean. A standardized ridge regression predicts this
correction, which is added to the mean. Supply a cloneable scikit-learn
regressor with `estimator=` to change the learner. Include preprocessing in
its pipeline so that each fit estimates its own transformations.

Series of very different size can share one fit. Each series is divided by
its own size before the regression, and its correction is multiplied back.
The size is the larger of two averages over the rows released so far: how far
the candidates move from the last observation, and how far their mean misses.
It works for values around or below zero, and a change of units in one series
does not move the forecasts of the others. A new series in `apply` uses the
size of its own forecasts.

A correction can also do harm, above all if one candidate is far off. So each
date looks at the errors of earlier dates first. `plain` in `fits` names the best of
the mean and the candidates so far, and `share` says how far the forecast moved from
it to the corrected one. The share is 0 until a trained correction has been tested on
at least `min_samples` rows. After that it is the largest one whose error can't be told
from the lowest. In the example the share is 0, so the next forecast is that of ridge.
On 200 hourly series of the M4 competition, with drift and the value of a day before as
candidates, the mean absolute scaled error falls from 1.61 to 1.16. That is the error of
the value of a day before alone. Pass `tested=False` to correct the mean in any case.

The correction can take the forecast outside the candidates' range. For a
convex combination of point forecasts, see [learned weights](blends.md).
To estimate intervals from the stack's own earlier errors, or apply its final
fit to a new set of candidate predictions, use the returned `Stack` object.

```python
bounds = forecast.intervals(result.backtest, result.future, level=0.9)
print(bounds[["unique_id", "ds", "prediction", "lower", "upper"]])
live = forecast.predict(data, {**baselines, **models}, horizon=2)
print(result.apply(live))
```

## Learn a quantile ensemble

Here two models use different lag sets to predict the 10th, 50th and 90th
percentiles. Each candidate supplies the same levels on every forecast row.

```python
from falak_ml import forecast

data = "examples/daily.csv"
models = {
    "recent": forecast.quantile_regression(lags=(1, 2, 3)),
    "weekly": forecast.quantile_regression(lags=(1, 7, 14)),
}
past = forecast.probabilistic(data, models, horizon=2, windows=12)
live = forecast.probabilistic(data, models, horizon=2)
combined = forecast.quantile_ensemble(past, live)
print(combined.leaderboard)
print(combined.fits[combined.fits.origin == combined.cutoff])
print(combined.future[["unique_id", "ds", "quantile", "prediction"]])
```

Within each group, a linear program minimizes total pinball loss over the
released forecast rows and levels, giving each pair equal importance.
Weights are nonnegative and sum to one. Each model gets the same weight
at all levels, so an ordered set of quantiles stays ordered. Crossing input
quantiles are rejected. This combines corresponding percentiles, which can
differ from percentiles of pooled samples.

Read the leaderboard by level. Lower pinball loss is better. Coverage is
the fraction of actual values at or below each prediction. Compare it with
the requested probability over enough dates to assess calibration. On this
small example, 31 of 48 actuals were at or below the ensemble's 90th percentile.
That is 65% coverage, a warning to check the upper tail before using this
forecast to plan capacity.

## Correct bias at each quantile

If both candidates underestimate demand on busy days, a convex combination
still underestimates demand. To allow a correction beyond the range of the
candidates, fit a gradient-boosted regressor at each probability level.

```python
corrected = forecast.quantile_ensemble(past, live, method="boosted")
print(corrected.leaderboard)
```

Each regressor sees the candidates' forecasts at one level relative to the
last known observation. It predicts the difference between the outcome and
the average candidate forecast, using pinball loss at that level. Falak adds
the corrections and sorts the resulting quantiles within each forecast.
Sorting prevents crossings. Check coverage on new dates because sorting
alone cannot guarantee calibration. These fits have no single set of model
weights. To compare this recipe against the underlying models and save the
choice, use [auto_quantiles](auto-quantiles.md) with `ensemble="boosted"`.

### Learn the median from uncertainty

If two series have similar medians but very different downside risk, use all
quantiles of all candidates as features for each predicted level.

```python
pooled = forecast.quantile_ensemble(past, live, method="pooled", by=())
print(pooled.leaderboard)
```

This method predicts the change from the last known value. It divides the
changes in each row by the largest absolute forecast change in that row
(or one for a flat forecast). That lets a series with small values learn
from a larger one. There are 64 histogram boosting iterations per quantile.
This works best with many released rows per group. With fewer than 40 rows
the trees cannot split. Use `by=()` to train across series and leads.
The output is sorted within each row, just as with `method="boosted"`.
In [auto_quantiles](auto-quantiles.md), set `ensemble="pooled", by=()`
to include this method in selection, prediction and refresh.

See the [M4 interval comparison](m4-quantiles.md) for coverage, direction
and median error on 773 weekly and hourly series.

## What the fit can see

- Use historical forecasts generated out of sample. At each origin, training
  includes only rows with `available_at < origin`. The final leaderboard can
  score published outcomes that were unavailable when forecasting.
- By default, each lead has its own fit across all series. Use
  `by=("unique_id", "horizon")` for a separate fit per series and lead,
  `by=("unique_id",)` to pool leads, or `by=()` for one global fit.
- Each group starts without a correction until `min_samples` forecast rows
  have been released, eight by default. Quantiles start with equal weights. Levels in a quantile forecast count
  once. With overlapping windows the same observation can score several
  forecasts. Check `fits.n_released` and `fits.cold_start` at each origin.
- Use at least two distinct models with matching origins, series, leads,
  dates, references, outcomes and availability times. Optionally set
  `candidates=["weekly", "ridge"]` to select an ordered subset. By default
  `auto`, `ensemble` and `vote` are excluded.
- `apply` reuses the last fit on matching forecasts at or after `cutoff`.
  Call the original ensemble function again with updated historical and
  future predictions to learn from newly released observations.
- A group can refit when new outcomes arrive. Each linear quantile fit adds a
  slack variable per released forecast row and level. Large panels with many
  origins can require many solves, so start with a few levels and windows.
