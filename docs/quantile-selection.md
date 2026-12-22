# Select a model for quantile forecasts

Use `forecast.select_quantiles` when an inaccurate upper or lower forecast
matters as much as an inaccurate median. It compares regression recipes
on their calibrated forecasts, refits the winner and returns a
[Predictor](predictor.md) ready to forecast new dates.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

t = np.arange(100)
history = pd.DataFrame({
    "ds": pd.date_range("2024-01-01", periods=len(t)),
    "y": 40 + 0.1 * t + 4 * np.sin(2 * np.pi * t / 7),
})
levels = (0.1, 0.5, 0.9)
result = forecast.select_quantiles(
    history,
    {
        "daily": forecast.regression(lags=(1, 2)),
        "weekly": forecast.regression(lags=(1, 7, 14), strategy="direct"),
    },
    horizon=2,
    quantiles=levels,
    horizon_weight=(2, 1),
    warmup_windows=9,
    windows=5,
    calibration_windows=9,
)
print(result.leaderboard)
print(result.selected_model)
counts = result.validation[["model", "origin", "horizon", "n_calibration"]]
print(counts.drop_duplicates().head())
future = result.predict_quantiles()
print(future[["ds", "quantile", "prediction"]])
```

## How to read the leaderboard

The example gives tomorrow twice the weight of the following day.
For target `y`, forecast `f` and probability `q`, the pinball loss is
`q * (y - f)` for an underforecast and `(1 - q) * (f - y)` for an
overforecast. At the 90th percentile, underforecasting by one unit
costs nine times as much as overforecasting by one unit.

- `pinball` averages this loss equally across quantiles, then across
  forecast rows using lead weights. By default the lowest wins. A tie goes to
  the first matching recipe in the input mapping.
- `wql` is twice that loss divided by the weighted mean absolute target.
  It is undefined (`NaN`) when every positively weighted target is zero.
- `n` counts forecasts with positive lead weight before expansion by
  quantile. Overlapping windows count each issuance separately.

Use `result.leaderboard` to compare candidates and `result.validation` to
inspect individual misses. The fitted predictor retains only the winner.
Its own `leaderboard()` reports point errors for that model and its
single-member ensemble.

## Comparing series with different scales

A miss of ten units can be large for a store and tiny for a warehouse.
By default, `average="micro"` gives every forecast the specified lead
weight and ranks by loss in target units. For equal influence per series,
use `average="macro"`. Falak computes WQL separately for each scored
series, then ranks by the arithmetic mean of those ratios. Each series
must have positive weighted absolute target volume. The reported
`pinball` column is then the mean of the individual raw losses and can
order the candidates differently.

This example reuses the history above and compares forecasts for two
sites. It also measures uncertainty separately at each site.

```python
panel = pd.concat([
    history.assign(unique_id="north"),
    history.assign(unique_id="south", y=100 * history["y"]),
], ignore_index=True)
comparison = forecast.select_quantiles(
    panel,
    {
        "daily": forecast.regression(lags=(1, 2)),
        "weekly": forecast.regression(lags=(1, 7, 14)),
    },
    horizon=1,
    quantiles=(0.25, 0.5, 0.75),
    average="macro",
    calibration="series",
    fallback="error",
    cutoffs=history["ds"].iloc[[40, 45, 53, 68, 79]].tolist(),
    warmup_windows=3,
    calibration_windows=3,
)
print(comparison.leaderboard)
outlook = comparison.predict_quantiles()
print(outlook[["unique_id", "quantile", "prediction", "calibration_scope"]])
```

Choose calibration independently of the ranking rule.

- `calibration="pooled"` combines all IDs for each model and lead.
- `calibration="series"` uses only errors from the requested ID.
- A mapping such as `calibration={"A": "small", "B": "small", "C": "large"}`
  combines errors within each named group. Supply one entry per ID.

For sparse groups, the default `fallback="pooled"` uses all IDs for that
model and lead whenever any requested quantile needs more evidence.
All levels for that forecast use the same sample. Inspect
`calibration_scope` and `n_calibration` in validation or future forecasts
to see where pooling occurred. If residual scales differ substantially,
use `fallback="error"` and provide enough history per group.

## Save the full comparison

Save the selection to reuse its quantiles, group mapping, fallback and
lead weights. Loading restores the fitted winner. It also replays the
validation forecasts and checks the leaderboard against the stored point
forecasts and release times, without retraining the candidates.

```python
comparison.save("quantiles.falak")
restored = forecast.QuantileSelection.load("quantiles.falak")
pd.testing.assert_frame_equal(restored.leaderboard, comparison.leaderboard)
pd.testing.assert_frame_equal(restored.predict_quantiles(), outlook)
```

The file contains training history and the warmup and scored forecasts
and outcomes for every candidate. It stores fitted parameters and
held-out calibration errors for the winner alone. Saving requires a
winner supported by [Predictor.save](predictor.md). Saving the predictor
alone omits the selection settings and the other candidates' results.

Protect the file like the underlying data and use files from trusted
sources. The checksum detects corruption but cannot establish who wrote
the file. The current format limits the embedded predictor to 1 GiB and
the comparison metadata to 64 MiB. To bound replay work, the number of
point forecast rows including warmup times the number of quantiles must
be at most two million. Rows times scored windows must be at most
200 million.

## Which observations count

1. Warmup windows collect out-of-fold signed errors, actual minus point
   forecast. The default distance between origins is the forecast horizon.
2. At each scored origin the model trains again. Each quantile adds a
   finite-sample order statistic from earlier forecasts whose targets
   were released **strictly before** that origin. An outcome released exactly
   at issue time cannot affect that forecast.
3. After ranking, the winner gets separate, later calibration windows
   spaced one horizon apart. Selection labels must have been released
   before the first such window. Only the new errors calibrate deployment.
   The final fit uses the full released history.

Use `cutoffs` in place of `windows` and `step` to compare on particular
dates. Supply issue dates for all series or a table with `unique_id` and
`origin` for a different schedule per series. The earliest `warmup_windows`
distinct dates collect errors. Every later date in the schedule is scored.
Each requested horizon must fit before the deployment calibration period.

Each model and lead needs at least nine eligible errors to estimate the
10th and 90th percentiles, including leads with zero score weight.
Increase `warmup_windows` or `step` for delayed releases or overlapping
origins. Increase `calibration_windows` for more deployment errors.
When releases are delayed, supply `available_at` and ensure the final
calibration outcomes have arrived before the first future forecast.

The default candidates are ridge and extremely randomized trees.
You can supply named `regression` or `lag_regression` recipes, use the same
feature arguments as `Predictor` and pass future inputs to its forecast
methods. Keep a later test period outside this workflow to measure the
chosen model independently.
