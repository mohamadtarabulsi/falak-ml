# Combine quantiles on separate validation periods

Use `layered_quantiles` to learn which models work for each series, then learn
which combinations work at each forecast horizon. Reserve the last dates to
compare all candidates with the same set of weights you will use live. For
continually updated weights, see [rolling combinations](blends.md).

## Run a two-day forecast

Run from the repository root with [quantile regression](tabular-quantiles.md)
installed. Each candidate predicts the 10th, 50th and 90th percentiles.

```python
from falak_ml import forecast
from falak_ml.forecast.layered import layered_quantiles

models = {
    "recent": forecast.quantile_regression(lags=(1, 2, 3)),
    "weekly": forecast.quantile_regression(lags=(1, 7, 14)),
    "mixed": forecast.quantile_regression(lags=(1, 2, 3, 7)),
}
data = "examples/daily.csv"
past = forecast.probabilistic(data, models, horizon=2, windows=12, step=1)
future = forecast.probabilistic(data, models, horizon=2)
result = layered_quantiles(past, future, windows=(4, 4))
print(result.schedule)
print(result.leaderboard.groupby("model").pinball.mean().sort_values())
print(result.future.head())

```

The example evaluates four held-out forecast origins on the bundled data.
Mean pinball loss across the three levels was 1.472 for the two-layer
forecast, 1.536 for equal weights and 1.508 for a median. The single
`recent` model had the lowest loss at 1.428. The short evaluation spans
overlapping targets. Use more origins and multiple seasons for a deployment
decision, and reserve fresh data if you change the models after inspection.

## Read the schedule

Choose the candidate models and block sizes **before** inspecting the final
period. Supply genuine out-of-sample predictions from
[`probabilistic`](probability.md) or matching frames. If you export forecasts
from another library, preserve the actual release time in `available_at`.
The schedule cannot recover what an external model knew during training.

| Block | Forecast origins in this example | What contributes |
| --- | --- | --- |
| First | March 25–28 | March 25–27 train series-specific combinations |
| Second | March 29–April 1 | March 29–31 train horizon-specific combinations |
| Holdout | April 2–5 | All four origins measure errors with both layers frozen |
| Live | April 7 | Base forecasts only |

`windows=(4, 4)` allocates four origins to each training block before release
checks. All remaining backtest origins belong to the holdout. Each origin
qualifies only when **all** targets across leads and series were published
strictly before the next block started. For holdout scoring, the deadline
is the live forecast origin. The two-day forecast issued on March 28
includes a March 29 observation, so it misses the first deadline. A release
exactly at the deadline also misses it. See `result.schedule` for excluded
origins. If any block has no complete origins, use a longer backtest or
increase `step`.

## Inspect and reuse the weights

The first layer produces the mean and median at each level, plus two fits.
The greedy fit adds one member at a time with replacement and keeps the
prefix with the lowest mean pinball loss. Set `ensemble_size` to bound the
number of additions. Pass an ordered list in `candidates` for a subset or a
preferred greedy tie order. The linear fit minimizes pinball loss under
nonnegative weights that sum to one. The second layer learns another linear
combination over all original forecasts and the four first-layer results.
Sharing weights across levels keeps the quantiles ordered.

- Inspect `result.fits` for member weights. The mean and median have no
  fitted parameters. Read `result.backtest` for held-out predictions and
  `result.leaderboard` for losses by model and quantile.
- Group the first and second fits with `first_by` and `by`. Each accepts
  `("unique_id",)`, `("horizon",)`, both keys or `()` for one shared fit.
  Pool across series in both stages to transfer to new series.
- Call `result.apply(new_forecasts)` at the original live origin or later.
  Supply the same models and quantiles for every target, with groups covered
  by both fits. Refit the base models separately as new data becomes available.

The [Darts ensemble tutorial](https://unit8co.github.io/darts/examples/19-EnsembleModel-examples.html)
covers averaging and regression ensembles. The
[AutoGluon time series ensemble guide](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-ensembles.html)
describes greedy, linear and median combinations and separate validation
windows for successive layers. Falak fits these quantile combinations from
forecast tables with explicit release cutoffs. It combines corresponding
percentiles, so the result gives marginal quantiles for each date. To retain
dependence across a whole forecast path, use [sample paths](probability.md).

## Save a fitted quantile blend

Save both sets of weights and their grouping rules together. Reloading
restores the fitted layers and reports without rerunning selection.

```python
result.save("quantiles.falak")
restored = forecast.LayeredQuantiles.load("quantiles.falak")
assert restored.apply(future).equals(result.future)
assert restored.leaderboard.equals(result.leaderboard)
```

For the next forecast, pass fresh quantiles to `restored.apply` with the
same model names and levels. Keep the base models separately. The archive
includes forecast tables and released historical outcomes, so treat it as
sensitive. It omits target values still unavailable at the live origin.
The versioned JSON payload is limited to 64 MiB. Its checksum detects
accidental corruption. Load files from a trusted source.
