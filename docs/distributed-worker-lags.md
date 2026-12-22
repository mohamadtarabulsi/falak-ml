# Train shared lag models on Ray or Spark

To capture weekly seasonality, combine a trailing average with the same
weekday in earlier weeks. Pass `lag_features` to the pooled Ridge, LightGBM
or XGBoost fit on either engine. The [Ridge feature cache](distributed-ridge-preprocessing.md)
and worker prediction functions take the same mapping for a fresh fit.

## Check two stores against a local model

Run `python -m pip install "falak-ml[ray]"` and run this script with Python.
For Spark, run `python -m pip install "falak-ml[spark]"` and Java, then run
the script with `ENGINE=spark`. Use a fresh directory for each run. Both
examples save a portable model and check its predictions after stopping the
workers. They also cap the forecasts on workers at the stores' daily capacity.

```python
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from falak_ml import forecast

day = np.tile(np.arange(63), 2)
panel = pd.DataFrame(
    {
        "unique_id": np.repeat(["east", "west"], 63),
        "ds": pd.Timestamp("2026-01-01") + pd.to_timedelta(day, unit="D"),
        "y": 20 + day / 5 + 3 * (day % 7) + np.repeat([0, 18], 63),
    }
)
features = dict(
    rolling=(7,),
    seasonal=((7, 3),),
    expanding=True,
    statistics=("mean", "std"),
    ewm=0.25,
)
target = dict(log1p=True, differences=(1, 7))
settings = dict(as_of="2026-03-05", horizon=3, lag_features=features, **target)

callbacks = dict(after_predict=lambda demand: demand.clip(lower=0, upper=52))

if os.getenv("ENGINE", "ray") == "spark":
    os.environ["PYSPARK_PYTHON"] = sys.executable
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    try:
        data = spark.createDataFrame(panel).repartition(2)
        fitted = forecast.fit_spark_ridge(data, **settings)
        issued = forecast.predict_spark_ridge(
            data, fitted=fitted, horizon=3, **callbacks
        ).toPandas()
    finally:
        spark.stop()
else:
    import ray

    ray.init(address="local", num_cpus=2, include_dashboard=False)
    try:
        shards = [ray.put(g) for _, g in panel.groupby("unique_id")]
        fitted = forecast.fit_ray_ridge(shards, **settings)
        refs = forecast.predict_ray_ridge(
            shards, fitted=fitted, horizon=3, **callbacks
        )
        issued = pd.concat(ray.get(refs), ignore_index=True)
    finally:
        ray.shutdown()

forecast.save_regression(fitted, "stores.falak")
restored = forecast.load_regression("stores.falak")
reference = forecast.lag_regression(Ridge(solver="svd"), scale=True, **features)
local = forecast.fit_regression(
    panel, forecast.transform(reference, **target), horizon=3
)
predictions = restored.predict()
pd.testing.assert_frame_equal(predictions, local.predict(), rtol=1e-8)
expected = local.predict(**callbacks)
assert predictions["prediction"].max() > 52
assert expected["prediction"].max() == 52
pd.testing.assert_frame_equal(
    issued[expected.columns].sort_values(
        ["unique_id", "ds"], ignore_index=True
    ),
    expected,
    check_dtype=False,
    rtol=1e-8,
)
print(issued)
```

The first forecast date is March 5. With the default offset of one, its
seasonal statistics use the transformed observations on February 26,
February 19 and February 12. A late
observation can make an earlier training row unavailable. Set
`available_at` to each target's publication date so the worker can check
the observation at each simulated origin. The final fit above requires
all supplied targets to be available by March 5.

## Run a fitted model on the workers

Train one model on all stores, then keep each store's rolling state near its
observations. Falak sends the feature recipe and the same numeric tables
used in [portable models](persistence.md). Workers build lags from the
supplied history, which can contain stores the model has never seen.

- For linear regression, Ridge, Lasso, Elastic Net and Huber regression,
  workers receive coefficients plus any fitted `StandardScaler` parameters.
  The generic functions label these forecasts `linear` because saved
  coefficients may omit the solver name. The Ridge-specific functions
  retain their `ridge` label.
- For random forests, Extra Trees and supported numeric boosters including
  LightGBM and XGBoost, workers receive tree nodes and intercepts.

For example, fit on the first seven weeks of the panel above. Run the
following inside the Ray session after constructing `shards`.

```python
from sklearn.ensemble import RandomForestRegressor

train = panel[panel["ds"] < "2026-02-19"]
model = forecast.lag_regression(
    RandomForestRegressor(n_estimators=32, random_state=7), **features
)
forest = forecast.fit_regression(train, model, horizon=3)
checks = forecast.predict_ray_regression(
    shards, fitted=forest, horizon=3, n_windows=4, step=3
)
print(pd.concat(ray.get(checks), ignore_index=True))
state = forecast.start_ray_regression(shards, fitted=forest)
print(pd.concat(ray.get(state.predict(horizon=3)), ignore_index=True))
```

With Spark, use `predict_spark_regression(data, ...)` and
`start_spark_regression(data, ...)` on the Spark DataFrame. Call
`state.unpersist()` after use. Both engines keep the model fixed across
evaluation windows. Each issue date must be on or after the fitted origin.

Use `updated = state.update(new_rows)` for incoming observations. This
advances lags and difference anchors while keeping the original scaling
fixed. A fresh transfer recalculates scaling from its supplied history.
Save the model separately from `updated.checkpoint()`. To resume, pass
the checkpoint shards or Spark DataFrame to the same start function
with `fitted=forest, resume=True`. A different set of trees, even with
the same shape, fails the checkpoint check.

For forecasts with known inputs, call
`state.make_future_dataframe(3, ids=["west"])` to get the exact
`unique_id` and `ds` keys. Omit `ids` to get dates for every store,
even if some stores reported later than others. Join the known inputs
and their availability timestamps to those keys. The result is a lazy
Spark DataFrame or one Ray object reference per original shard.

Call `state.get_missing_future(partial, 3, ids=["west"])` before the join
to list missing dates. Supply a Spark DataFrame or one partial frame per
original Ray shard. Only the key columns are required. A store with no
rows is missing its entire forecast grid. Duplicate or unexpected keys
raise an error when you read the result.

To forecast one store from a Ray or Spark snapshot, call
`state.predict(horizon=3, ids=["west"])`. The other stores stay available
for later predictions and updates. For models with known inputs, pass
`future` with rows for just the selected stores. Ray keeps the original
shard order, so pass an empty DataFrame for each shard without matches.
Those shards return empty result frames. Spark validates unknown IDs when
an action runs.

## Adjust forecasts on workers

`predict_ray_ridge` and `predict_spark_ridge` run the same callbacks for live
predictions and rolling backtests. The `predict` method on a Ridge stream
accepts them too. Use serializable functions that act independently on
each row. Workers can process different batches and retry tasks.

- `before_predict` receives a pandas DataFrame of model features, including
  any scaling. Return a DataFrame with the same index and column order.
- `after_predict` receives a Series in original units. Preserve its index
  of `unique_id`, `ds` and `horizon`. Recursive forecasts use the adjusted
  predictions at subsequent steps, including steps bridging a delay in
  target publication.
- Return finite values from both functions. Callbacks apply to that
  prediction request only. They do not alter the fit or checkpoint.

## Train on changes and predict in original units

Both target options also work without `lag_features`. Set `log1p=True`
only for targets strictly greater than −1. Set `differences=7` for a
weekly difference on daily data, or pass multiple lags in the order to
apply them. The example takes a log first, then differences over one and
seven days. Each store needs eight extra observations before feature
construction. Scaling, if enabled, follows these transformations.

Prepared training targets use the transformed scale. Predictions and
references use the original units. Pass raw levels to `update`. The saved
model carries each series' last levels for inversion. A worker can also
use the fitted Ridge on new series, initializing these levels from the
released history for each ID. Ridge stream checkpoints include the levels
needed for the next update and reject a mismatched transformation.

## Choose the history each feature sees

- Leave `lag_features` out for the original `windows` and `ewm` defaults.
  Providing a mapping switches to [lag_regression](pooled-lags.md).
  Put both `rolling` and `ewm` inside the mapping when you need them.
  Custom top-level `windows` or `ewm` conflict with this mode.
- Choose point lags separately with `lags`. Setting `offset=2` inside the
  mapping moves rolling, expanding and exponentially weighted statistics
  back one extra period, and seasonal statistics back one extra season.
  Point lags stay unchanged.
- For fixed-window quantiles, use
  `lag_features={"rolling": (7,), "quantiles": (0.1, 0.9)}`.
  Expanding quantiles would require retaining all historical targets and
  cannot be combined with this bounded state.
- Each worker needs room for complete series. Ray requires each ID on just
  one shard. Spark groups the rows by ID. For portable prediction, the
  driver retains recent observations and running statistics for each ID.
  Use the fitted model's `update` method to advance this state without
  retraining, or supply the saved fit for worker prediction.

See [Dask lag features](distributed-lags.md) for the same feature family
with a distributed Dask estimator.
