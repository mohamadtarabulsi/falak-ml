# Fit a shared ridge forecast on Spark

Use `fit_spark_ridge` when histories live in a Spark DataFrame and series
should share regression coefficients. Spark workers build lag features and
reduce eligible training rows to compact matrices. The driver solves the
pooled ridge problem and returns a portable [fitted regression](global.md).
For independent models or rolling backtests, see [Spark per series](spark.md).

## Train on Spark and predict offline

Run `python -m pip install "falak-ml[spark]"` and a Java runtime supported by
PySpark. Use Spark Classic with the same Python environment on the driver
and workers. The following example runs two local Spark tasks at a time.
On a cluster, use the existing session and a Spark table instead.

```python
import datetime
from pathlib import Path
import tempfile

from pyspark.sql import SparkSession

from falak_ml import forecast

spark = (
    SparkSession.builder.master("local[2]")
    .appName("shared-ridge")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)
try:
    rows = [
        (str(store), datetime.date(2026, 1, day), store * day + day % 5)
        for store in (1, 2)
        for day in range(store, 25)
    ]
    history = spark.createDataFrame(rows, ["unique_id", "ds", "y"])
    fitted = forecast.fit_spark_ridge(
        history,
        as_of="2026-01-25",
        horizon=3,
        strategy="direct",
        alpha=0.7,
    )
    live = forecast.predict_spark_ridge(history, horizon=3, fitted=fitted)
    shifted = history.selectExpr(
        "unique_id",
        "if(unique_id = '2', date_add(ds, 3), ds) AS ds",
        "y",
    )
    independent = forecast.predict_spark_ridge(
        shifted, per_series=True, fitted=fitted
    )
    assert independent.select("origin").distinct().count() == 2
    uneven = forecast.predict_spark_ridge(
        history.where("unique_id = '1' OR ds <= DATE '2026-01-22'"),
        per_series=True,
        as_of="2026-01-25",
    )
    assert uneven.where("bridge = 2").count() == 1
    folds = forecast.predict_spark_ridge(
        history, horizon=2, n_windows=3, step=1
    )
    assert live.count() == 6
    assert folds.count() == 12
finally:
    spark.stop()

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "stores.falak"
    forecast.save_regression(fitted, path)
    restored = forecast.load_regression(path)
    future = restored.predict()
    assert len(future) == 6
    print(future[["unique_id", "ds", "prediction"]])
```

## Input and model choices for `fit_spark_ridge`

- Supply a batch Spark DataFrame with string or integer `unique_id`,
  dates or timestamps in `ds`, and finite numeric `y`. Spark Connect lacks
  the required RDD interface.
- Falak reads a `TIMESTAMP` with the date and hour that the session time
  zone displays. Write `as_of` on the same clock. Set the session time zone
  to UTC for hourly data, since local clocks repeat or skip an hour.
- Each series may start on a different date. It must be contiguous at
  `freq` and end exactly one step before the first forecast timestamp
  `as_of`. Pass released history only. If supplied, `available_at` must
  precede `as_of`. Training respects delayed releases at each lag origin.
  `as_of` defaults to the date after the last row of all series. With
  `short="skip"`, series with too few rows for the lags or an earlier end are
  left out, and a warning names them.
- Pass numeric covariate names in `known`, `static` or `past`. Known
  inputs require `known_at` and future values in `predict(future=...)`.
  Historical inputs require direct or stacked forecasts beyond one step.
  Set `sample_weight` to a column of nonnegative target-date weights.
- `strategy="recursive"` trains one one-step model and feeds back forecasts.
  `"direct"` fits each lead separately. `"stacked"` pools all leads with an
  extra lead feature. By default, each history is standardized separately
  and predictions return to original units. Set `scale=False` to disable it.
  The positive ridge penalty `alpha` leaves the intercept unpenalized.

## Memory and precision for an offline model

Training starts immediately. Spark partitions by series ID and exchanges
batches of rows with the Python workers through Arrow. Each worker must fit
a complete series and a batch of histories in memory. Workers use
weighted centering and QR decomposition, then merge factors with a correction
for differences in group means. This preserves the pooled least squares
objective, subject to floating-point rounding. The driver receives reduced
matrices, quadratic in feature count per fitted lead, and the lag and update
state for every ID. Budget driver memory for that state and local predictions.
Use `update` on the restored model to advance history with fixed coefficients.
Run a new fit to retrain them.

## Predict and backtest on workers

By default `predict_spark_ridge` fits and predicts in the same call.
Series can start on different dates as in the example. Each history must be
contiguous at `freq`. By default histories end on the same observed date.
The forecast origin defaults to the next period. Optional `as_of` checks
that date. For live forecasts with `known` features, append their future
rows with null `y` and `known_at` strictly before the origin.

To issue from unequal ends on a shared date, set `per_series=True` and an explicit
`as_of` on every series' calendar. Each series must end before `as_of`.
Training stops at that series' first unpublished or missing target. Predictions
bridge the gap to `as_of` and return only the requested horizon. Supply
timely known features for the entire bridge and horizon. Inspect `bridge`
and `train_end` in the result. Direct and stacked strategies train through
the longest bridge plus the horizon, so large gaps can be expensive.

Pass `n_windows` for historical forecasts with a shared observed end.
By default each origin gets its own shared fit. Origins are `step` periods
apart, defaulting to `horizon`. At each origin every worker stops before
the earliest unreleased target across all series. Forecasts bridge that
gap and return only the requested horizon. Set `max_history` to limit the
released history per series.
Each series keeps its own history length, shown in `n_train`. Every series
must have enough released history for its lags at every origin.
Historical results include `actual` and `available_at` for later evaluation.
When scoring as of a cutoff, use only rows released before that cutoff.

Each call returns a Spark DataFrame. Use Spark aggregations or write the
results directly to distributed storage. The calendar check and training
are eager. Predictions run on Spark when you request the results. Use a
stable snapshot across all three passes. Persist expensive inputs before
calling and retain them until the output action finishes. The driver needs
the common cutoffs and the reduced factors for all windows.

## Reuse a fitted model on workers

For independent issue dates, pass `fitted` and `per_series=True` and omit
`as_of`. Each series forecasts from the period after its last observation.
With `n_windows`, each series instead counts its historical windows back
from its own last observation. Publication delays only hold back that
series. The same fit must predate or match the earliest issue date across
all series and windows. This guard prevents later series from leaking
training labels into earlier forecasts. Inspect `origin` and `bridge` per ID.

The `live` call above reuses the coefficients from training. You can pass
a model from `load_regression` the same way. Workers receive the estimators
and feature settings. They rebuild lag buffers and any per-series scaling
from the supplied histories as in [transfer](transfer.md), including for
existing IDs. This can change the scale after new observations arrive.
Use the local model's `update` to preserve its original scale.

Supply complete histories for the IDs you want, including any new series.
Use an untransformed Ridge fit with numeric features shared by all leads.
The archive reader represents linear estimators by their coefficients.
Keep the original feature names and frequency. Only `as_of` can override a
fit option. The earliest forecast must be at or after the fitted origin.
For direct and stacked models, fit every lead through the longest bridge
plus the requested horizon. With `n_windows`, the coefficients stay fixed
across folds. Each fold still rebuilds its own released history.
