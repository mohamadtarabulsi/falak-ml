# Learn forecast weights by series and lead

A weekly baseline may work best for one store two days ahead while a regression
wins tomorrow. Use `forecast.blend` to learn different weights for each store
and lead from predictions you already have. It accepts one or more
`forecast.run` results and never refits the underlying models.

## Compare the combination with its components

Install the `forecast` extra and run this example from the repository root.

```python
from falak_ml import forecast

data = "examples/daily.csv"
baselines = {"last": forecast.seasonal(1), "weekly": forecast.seasonal(7)}
models = {"ridge": forecast.model("ridge", strategy="direct")}
first = forecast.run(data, baselines, horizon=2, windows=12, level=None)
second = forecast.run(data, models, horizon=2, windows=12, level=None)

result = forecast.blend(first, second)
print(result.leaderboard[["model", "mae", "direction_accuracy", "score"]])
print(result.weights[result.weights.origin == result.cutoff])
print(result.future[["unique_id", "ds", "prediction"]])
```

Across these 48 forecasts, Ridge had the smallest mean absolute error. The
combination matched its direction accuracy and improved on both baselines.

| Model | MAE | Direction accuracy |
| --- | ---: | ---: |
| Ridge | 3.19 | 85.4% |
| Blend | 3.80 | 85.4% |
| Weekly | 4.23 | 79.2% |
| Last value | 9.96 | 0.0% |

The last-value forecast always predicts a flat outcome. None of the actual
changes in this example were flat.

## Decide where to share evidence

| Argument | One set of weights for |
| --- | --- |
| `by=("unique_id", "horizon")` (default) | Each series and lead |
| `by=("unique_id",)` | All leads of a series |
| `by=("horizon",)` | All series at a given lead |
| `by=()` | All forecasts |

Pooling gives the fit more observations per group. Choose the groups and
objective before evaluating the result. If you use this leaderboard to tune
them, reserve a later period for a final check.

The default `metric="balanced"` gives 35% to typical value error, 30% to
wrong direction, 10% to bias, 15% to large errors and 10% to the weakest
lead. A higher `score` is better. Pass a `forecast.Ranking` to change these
weights. For `metric="mae"` or `metric="smape"`, use `direction=True` to
minimize wrong directions first, or `direction_penalty` to set a cost per
miss. Direction compares each prediction and actual with the last released
value at that origin. Up, down and flat are distinct.

## Audit each decision

- At each origin, the fit uses only historical rows with
  `available_at < origin`. The leaderboard evaluates the resulting
  `result.backtest` forecasts against all recorded outcomes, including those
  published too late to affect the final fit.
- Each group starts with equal weights until `min_samples` rows have been
  released (default 3). Inspect `cold_start` and `n_released` in
  `result.weights`. Overlapping windows can contribute multiple forecasts of
  one target to the same group.
- Each of up to `ensemble_size` rounds (default 16) adds the model that most
  improves the combination or increases the loss least. A model may appear
  more than once. Its weight is its share of selections up to the best round.
  Set `ensemble_size=1` to pick just one model after the cold start.
- Use distinct model names across runs and the same origins, series, leads,
  targets, references, outcomes and release times. The default candidates
  exclude `ensemble`, `auto` and `vote`. Ties favor alphabetical order.
  Pass `candidates=["ridge", "weekly"]` to choose a subset and tie order.

For a single set of weights trained once and evaluated on a fixed holdout,
see [automatic forecasting](automatic.md).

## Reuse weights and calibrate intervals

```python
live = forecast.predict(data, {**baselines, **models}, horizon=2)
combined = result.apply(live)
print(forecast.intervals(result.backtest, combined, level=0.9))
```

`apply` accepts one or more prediction frames at a single shared origin on
or after `result.cutoff`. Include every fitted candidate and use groups seen
during fitting. Extra models are ignored. The weights stay fixed until you
create a new blend from updated runs. For prediction intervals, calibrate
against historical errors of the combined forecast.
