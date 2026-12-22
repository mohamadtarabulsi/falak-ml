# Forecast quantiles and paths with regression forests

Use `forest_quantiles` when each lead needs a median and prediction bands.
Use `forest_samples` when decisions depend on multiple dates, such as
whether three days of total demand will exceed stock.

## Backtest prediction bands

```python
from sklearn.ensemble import ExtraTreesRegressor

from falak_ml import forecast

data = "examples/daily.csv"
trees = ExtraTreesRegressor(
    n_estimators=64, min_samples_leaf=4, random_state=1
)
models = {
    "direct": forecast.forest_quantiles(estimator=trees),
    "stacked": forecast.forest_quantiles(estimator=trees, strategy="stacked"),
}
past = forecast.probabilistic(data, models, horizon=2, windows=3)
print(forecast.distribution_scores(past))
```

The direct strategy fits one forest per lead. The stacked strategy pools
training pairs across leads and includes the lead as a feature. Both
return the 10th, 50th and 90th percentiles by default. Set
`quantiles=(0.05, 0.5, 0.95)` for a nominal 90% central interval.
Check empirical coverage and pinball loss over many forecast origins.

For each query, every tree assigns equal weight to all historical outcomes
in its matching leaf. Each tree gets the same total weight regardless of
leaf size. The forecast at probability *q* is the smallest outcome whose
cumulative weight reaches *q*. This uses the distribution of observed
outcomes within each leaf, which can be wide even when tree means agree.
The weighting follows Meinshausen's
[Quantile Regression Forests](https://www.jmlr.org/papers/volume7/meinshausen06a/meinshausen06a.pdf)
(2006). Every eligible training row contributes once per tree, including
rows left out of the bootstrap sample used to learn its splits.

## Simulate three-day totals

```python
draws = forecast.probabilistic(
    data,
    {"forest": forecast.forest_samples(samples=512, seed=42)},
    horizon=3,
)
totals = draws.groupby(["unique_id", "sample"])["prediction"].sum()
print(totals.groupby(level="unique_id").quantile([0.1, 0.5, 0.9]))
```

Each path selects a tree uniformly and then a training outcome uniformly
from its matching leaf. A single one-step forest repeats this process for
each date using that path's own lag and rolling features. The draw number
connects dates within an ID. Draws across IDs are independent conditional
on their features, so summing across IDs ignores shared shocks.

## Inputs and limits

- Both functions pool training rows across aligned series. Use the lag,
  rolling, calendar and scaling options from `forecast.regression`.
  Pass `known`, `past`, `static` and `categorical` columns through
  [probabilistic](probability.md). Include known inputs for every step
  from the last released target through the end of the forecast.
- The default estimator is a 64-tree `RandomForestRegressor` with a
  minimum leaf size of four. With a custom forest, set the estimator's
  `random_state` to reproduce splits and `seed` to reproduce path draws.
- Outcomes stay within the range of pooled training targets in fitting
  units. Small leaves may give narrow bands and repeated quantiles.
  Memory for the leaf index grows with trees times training rows.
  Stacking includes one training row for every eligible origin and lead.
