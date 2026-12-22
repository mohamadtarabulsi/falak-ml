# How likely is an increase?

A point forecast of 102 after observing 100 could mean a near-certain
small increase or a long shot at a large one. Sample complete trajectories
and count how many finish above, at or below the last published value.

```python
from falak_ml import forecast

data = "examples/daily.csv"
models = {
    "same weekday": forecast.npts_samples(period=7, seed=42),
    "recent": forecast.npts_samples(decay=0.03, seed=42),
}
future = forecast.probabilistic(data, models, horizon=3)
probabilities = forecast.direction_probabilities(future)
print(probabilities[[
    "model", "unique_id", "ds", "reference", "p_down", "p_flat", "p_up"
]])
```

The same draw number traces one possible future for a series across
leads. A probability of 0.7 means seven in ten of the simulated outcomes
moved that way. Check these frequencies against outcomes before using
them to make decisions. You can also pass the output of
[forecast.paths](paths.md) to `direction_probabilities` to use the
observed forecast errors of an existing point model.

## Score the distribution

```python
history = forecast.probabilistic(
    data, models, horizon=3, windows=14, step=1
)
print(forecast.distribution_scores(history, by=("horizon",)))
```

- **CRPS** measures how far the entire distribution is from the observed
  value, in target units. Falak uses the fair version, which has the same
  expected value for 20 draws as for 1,000. It can fall below zero for a
  single outcome. For a single draw it equals absolute error.
  See [Ferro (2014)](https://doi.org/10.1002/qj.2270).
- **Brier** sums the squared errors of the three direction probabilities.
  Zero means certainty in the right class. Two means certainty in a wrong
  class. The reference for all leads is the last value released before
  the forecast origin.
- **n** counts forecast outcomes. Sampling more trajectories does not give
  a model more weight. Adjacent windows can share target dates.

## Train a regression model for each quantile

```python
bands = forecast.quantile_regression(
    (0.1, 0.5, 0.9), lags=[1, 2, 7, 14]
)
past = forecast.probabilistic(
    data, {"trees": bands}, horizon=2, windows=4
)
print(forecast.distribution_scores(past))
print(forecast.probabilistic(data, {"trees": bands}, horizon=2))
```

Each lead uses a separate gradient-boosted tree ensemble per probability.
Use `estimator_factory` to supply a different quantile estimator.
Predictions are sorted within each row to resolve quantile crossing.
Smaller pinball loss is better. Compare coverage, the share of observations
at or below the forecast, to its nominal quantile. Ties can increase
coverage on discrete data. Marginal quantiles alone do not describe how
the steps of a trajectory depend on each other.

## Use a custom model

Implement `model(history, future, *, freq)` as for a
[point forecast](forecast-panel.md). Include one row per `unique_id`,
`ds` and zero-based `sample`, or per `unique_id`, `ds` and `quantile`
strictly between zero and one. Return numeric `prediction` values even
for the unscored dates bridging a publication delay. Use the same sample
labels or quantile levels at every origin. Separate calls are required
for draws and quantiles. The runner matches rows by key and rejects
missing values, duplicate keys and crossing quantiles.

Scores use the recorded outcome for every date in the supplied backtest.
For a live decision, restrict the input to rows with `available_at`
strictly before that decision. Keep a separate period for final evaluation.
