# Fit a shared ridge forecast on Ray

Use `fit_ray_ridge` when series share coefficients. Pass a Ray Dataset, or
frames that each hold complete series. Each task builds its own training rows.
A tree of Ray tasks combines their weighted QR factors. The driver solves
the pooled ridge problem and returns a [fitted regression](global.md)
that can predict after the cluster stops. For a separate model and rolling
backtest per series, see [Ray per series](ray.md).

## Train on two workers and predict offline

Run `python -m pip install "falak-ml[ray]"` in the same Python environment
on every node. This example starts a local Ray runtime. On a cluster, reuse
your existing connection and replace the generator with references to
pandas DataFrames from your own tasks.

```python
from pathlib import Path
import tempfile

import pandas as pd
import ray

from falak_ml import forecast
from falak_ml.forecast.ray_pooled import fit_ray_ridge


@ray.remote
def history(store, length=24):
    dates = pd.date_range("2026-01-01", periods=length)[store - 1 :]
    return pd.DataFrame(
        {
            "unique_id": str(store),
            "ds": dates,
            "y": store * dates.day + dates.day % 5,
            "available_at": dates + pd.Timedelta(6, "h"),
            "weight": 1.0 + (dates.day > 14),
        }
    )


ray.init(
    address="local",
    num_cpus=2,
    include_dashboard=False,
    object_store_memory=128 * 1024**2,
)
try:
    shards = [history.remote(store) for store in (1, 2)]
    fitted = fit_ray_ridge(
        shards,
        as_of="2026-01-25",
        horizon=3,
        strategy="direct",
        sample_weight="weight",
    )
    live = forecast.predict_ray_ridge(shards, horizon=3, fitted=fitted)
    short = history.remote(2, length=22)
    independent = forecast.predict_ray_ridge(
        [shards[0], history.remote(2, length=27)],
        per_series=True,
        fitted=fitted,
    )
    assert ray.get(independent[1]).origin.item() == pd.Timestamp("2026-01-28")
    uneven = forecast.predict_ray_ridge(
        [shards[0], short], per_series=True, as_of="2026-01-25"
    )
    assert ray.get(uneven[1]).bridge.item() == 2
    folds = forecast.predict_ray_ridge(
        shards, horizon=2, n_windows=3, step=1, sample_weight="weight"
    )
    assert len(ray.get(live[0])) == 3
    assert len(ray.get(folds[0])) == 6
finally:
    ray.shutdown()

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "stores.falak"
    forecast.save_regression(fitted, path)
    restored = forecast.load_regression(path)
    future = restored.predict()
    assert len(future) == 6
    print(future[["unique_id", "ds", "prediction"]])
```

## Prepare shards for `fit_ray_ridge`

- Pass a Ray Dataset, or an iterable of pandas frames, Ray object references
  to frames, or both. Each nonempty frame can hold several series. Keep each
  series entirely in one frame. Duplicate IDs across frames raise an error.
  Empty frames are skipped. See the shuffle example below for split data.
- Each series can start at a different time. Supply contiguous observations
  at `freq` up to one period before `as_of`, the first forecast timestamp.
  `as_of` defaults to the date after the last row of all series.
  Use `available_at` on all nonempty frames or none. All history must have
  been released strictly before `as_of`. Training also checks whether inputs
  were available at each simulated origin.
- A series with fewer rows than the lags need, or one that ended before the
  others, stops the fit. With `short="skip"` the fit goes on without it, and a
  warning names each series that was left out.
- Numeric `known` covariates need `known_at` and a future frame at prediction
  time. Pass series constants in `static` and historical features in `past`.
  For multiple steps with `past`, use `strategy="direct"` or `"stacked"`.
  Supply nonnegative target-date weights with `sample_weight`.
- By default the model uses recursive forecasts and per-series scaling.
  Set `scale=False` for unscaled training. Set a positive `alpha` for the
  ridge penalty. The intercept is unpenalized. These choices follow the
  [shared Spark estimator](spark-pooled.md).

## Fit from a Ray Dataset or split histories

When a file contains one day across all stores, the same store can appear
in many input blocks. Pass the Dataset as it is. Falak brings each store's
rows together on one worker before it builds features. `fit_ray_lightgbm`,
`fit_ray_xgboost`, `preprocess_ray_ridge`, `predict_ray_ridge` and
`predict_ray_regression` accept a Dataset too. Ridge and prediction divide
the series into one shard per CPU of the cluster. The tree models make four
shards per worker, so the trees don't depend on the size of the cluster.
Predictions come back one reference per shard, in ID order.

Call `forecast.partition_ray_series` yourself to choose the number of
shards, to use the shards more than once, or to start from pandas frames
that split a series. Keep the result to route later updates and future
features to the same workers. `start_ray_ridge` and `start_ray_regression`
need it.

For Ray Datasets, install `ray[data]` on every node. You can replace the
sample dataset below with `ray.data.read_parquet(...)`. If you already have
pandas frames or references to them, pass that iterable directly without
installing the data extra.

```python
import pandas as pd
import ray
import ray.data

from falak_ml import forecast

dates = pd.date_range("2026-01-01", periods=25)
daily = [
    pd.DataFrame({"unique_id": ["a", "b"], "ds": date, "y": [i, i * 2]})
    for i, date in enumerate(dates)
]

ray.init(
    address="local",
    num_cpus=2,
    include_dashboard=False,
    object_store_memory=128 * 1024**2,
)
try:
    data = ray.data.from_pandas([pd.concat(daily[:12]), pd.concat(daily[12:24])])
    fitted = forecast.fit_ray_ridge(data, as_of="2026-01-25")
    parts = forecast.partition_ray_series(data, partitions=2)
    state = forecast.start_ray_ridge(parts, fitted=fitted)
    latest = state.update(parts.align([daily[-1]]))
    first = ray.get(latest.predict(horizon=1)[0])
    assert first.ds.item() == pd.Timestamp("2026-01-26")
finally:
    ray.shutdown()
```

The shuffle sorts distinct IDs as strings and divides them into at most
`partitions` ranges with roughly the same number of series. Within one
batch, use matching columns across all nonempty blocks and either all
integer IDs or all string IDs. The shuffle preserves duplicate dates for
the estimator to validate. `parts.align` accepts sparse batches and rejects
unknown IDs. For a model trained with `known` features, pass
`future=parts.align(future_blocks)` to `predict`.

A Dataset is materialized as pandas blocks in the object store. Budget
space for the inputs, intermediate frames and final shards. Every split
task returns one piece per output range. Reduce `max_pending` to limit the
number of input blocks shuffled at once. Each final shard must fit on a
worker. The routing references live for the current Ray session.

## Plan memory and updates for an offline model

Each frame and its features must fit on a worker. Use a generator and
`max_pending` (default 32) to bound the number of shards submitted in
each batch. This cannot limit tasks you launched before calling the fit.
The driver retrieves the final summary, including matrices quadratic in
feature count per lead and lag state for every ID. Allow space for that
state and for local predictions. Floating-point rounding can vary slightly
with shard order. Call `update` on the restored model to advance its state
with fixed coefficients. Run a new fit to retrain the coefficients.

## Predict and backtest on workers

By default `predict_ray_ridge` fits and predicts in the same call.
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

Each call returns one Ray object reference per shard in input order.
Keep the frames on the workers by passing these references to downstream
tasks. The example fetches just the first shard. An empty input shard yields
an empty frame. Ray retains all input references across the calendar check,
pooled fit and prediction passes. Budget object storage for histories and
outputs. The driver keeps references, the common cutoffs and reduced factors
for all windows. The ID check runs on workers. `max_pending` limits the
submitted batches, leaving storage for existing references up to Ray.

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
