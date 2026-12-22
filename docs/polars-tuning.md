# Select and refit a model with Polars

Use `tune_polars` when the model, lag choices and cost of a missed
direction all matter. Give it a Polars frame, lazy query, CSV path or
Parquet path. It collects the selected columns once so each candidate
sees the same history. Reserve the last two forecast origins to measure how
well the winner generalizes. See [custom losses and resumable studies](polars-search.md)
to score each fold against its released history and resume a search.

```python
import polars as pl
from sklearn.linear_model import LinearRegression, Ridge

from falak_ml import forecast

history = pl.DataFrame(
    {
        "unique_id": ["a"] * 40,
        "ds": range(40),
        "y": range(40),
        "available_at": range(40),
    }
)
result = forecast.tune_polars(
    history.lazy(),
    {"linear": LinearRegression(), "ridge": Ridge()},
    horizon=3,
    windows=3,
    holdout=2,
    freq=1,
    configurations={
        "linear": {"lags": (1, 7)},
        "ridge": {"scale": True, "lags": (2, 3, 7)},
    },
    direction_penalty=5,
)
print(result.leaderboard)
print(result.holdout)
print(result.fitted.predict())
```

Each row of `result.backtest` records the model, forecast origin,
target date, lead, prediction, actual, release date and reference level.
The reference is the latest observation available at that origin. A late
revision to an older observation leaves a more recent reference in place.
Rows with unreleased outcomes stay visible and do not enter the scores.
For the same reference column on its own, use
`polars_cv(..., include_reference=True)`.

## Tune with store, product or promotion labels

List string or integer label columns in `categorical` and declare their
role as `known`, `past` or `static`. Every candidate then sees one
indicator per label. Each fold learns its labels from the rows released
by that date, so a label that appears later cannot affect an earlier score.

```python
stores = pl.DataFrame(
    {
        "unique_id": ["a"] * 40 + ["b"] * 40,
        "ds": list(range(40)) * 2,
        "y": [10 + 3 * (i % 2) for i in range(80)],
        "weather": ["dry", "rain"] * 40,
        "region": ["east"] * 40 + ["west"] * 40,
    }
)
labeled = forecast.tune_polars(
    stores,
    {"linear": LinearRegression(), "ridge": Ridge()},
    horizon=2,
    windows=2,
    holdout=2,
    freq=1,
    lags=(1, 2),
    past=("weather",),
    static=("region",),
    categorical=("weather", "region"),
)
print(labeled.fitted.categories)
print(labeled.fitted.predict())
```

`fitted` is a [CategoricalPolars](polars-categories.md) that accepts the
original columns. `calibrate` returns intervals for the same columns.
`auto_polars` takes the same option.

## Measure the winner on unseen dates

In this example, model selection uses three windows ending at date 33.
Only the winner is scored on dates 34 through 39. Inspect
`result.holdout_predictions` for individual misses. The winner trains
again at the first reserved origin and follows the requested refit
schedule from there. The final `result.fitted` uses all available data
for the next forecast.

With overlapping windows, selection still ends before the first reserved
origin. Labels released after selection closes cannot change the ranking.
Leave out `holdout` if you already have a separate test set.

## Calibrate the winner without retraining

`result.calibrate()` pairs the final model with errors from the reserved
origins. It works after both `tune_polars` and `auto_polars`. The example
above reserves two disjoint windows, enough for a 50% interval.

```python
calibrated = result.calibrate(level=0.5)
print(calibrated.predict())
```

With overlapping windows, calibration counts backward from the latest
origin and keeps regularly spaced windows at least one full horizon apart.
Unreleased outcomes and model selection errors never enter the estimates.
The fitted model still uses all available history, even if `refit=False`
kept the parameters fixed across the reserved origins.

The calibration starts at the original tuning cutoff, even if you have
since called `result.fitted.update(new_data)`. Use
`calibrated.update(new_data)` to advance the calibrated model independently.

Choose `asymmetric=True` for separate tails or `calibration_window=30`
for the latest 30 released errors per series and lead. A 90% interval
requires at least nine errors for a symmetric interval and 19 for
separate tails. Bounds stay null where support is too small. Once the
reserved dates are used for calibration, measure interval coverage on
later dates. See [saving and updating calibrated forecasts](polars-calibration.md).

## Set the price of a direction miss

With `direction_penalty=5`, the score is MAE plus five times the miss
rate. A ten percentage point reduction in misses is worth half a unit
of MAE. An unchanged forecast counts as a miss when the actual moves.
Use `direction=True` to minimize the miss rate first and break ties by
value error. Omit both options to minimize value error alone. Choose
`metric="balanced"` to combine normalized error measures across scales.
The [ranking guide](polars-ranking.md) shows how to use the same scores
in a comparison and a search, including RMSE, WAPE and sMAPE.

## Control the search

- Set `horizon=(1, 3)` for selected leads. Set `horizon_weight=(2, 0, 1)`
  to give the first lead twice the weight of the third.
- Set `refit=2` to retrain every other origin during evaluation. The
  winner always gets a fresh fit using all available history.
- Pass `time_limit` in seconds or `patience` in completed trials without
  improvement. The search checks the budget between candidates. A running
  fit and the final refit can extend beyond the budget. Read `result.search`
  to see how many candidates finished and why the search stopped.
- Pass `on_error="skip"` to go on when a candidate fails in a validation
  window, for example because its longest lag needs more rows than one series
  has. `result.failures` lists its name, stage, error type and message, as
  [`tune`](tuning.md#isolating-candidate-failures) does. Each candidate then
  builds its own features, so a search over many models with equal lags takes
  longer. The search raises if every candidate fails, and so does the winner
  if it fails on the holdout or in its final fit.

See [Polars forecasting](polars-run.md) for input formats and feature roles.
