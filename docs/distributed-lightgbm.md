# Fit a shared LightGBM forecast on Ray or Spark

Pool examples from related series across CPU workers. The workers build
a shared tree ensemble using LightGBM's data-parallel learner. The driver
receives the fitted trees and a bounded amount of history per series.
The saved forecast works on a laptop with the `forecast` extra alone.

## Try both engines

Run `python -m pip install "falak-ml[ray,spark]" 'lightgbm>=4.6,<5'` on the
driver and workers. For a single engine, choose only its extra. Spark Classic
needs a supported Java runtime. Run this example in a fresh directory on a
machine with two available CPUs.

```python
import os
import sys

import pandas as pd
import ray
from lightgbm import LGBMRegressor
from pyspark.sql import SparkSession

from falak_ml import forecast

days = pd.date_range("2026-01-01", periods=31)
shards = [
    pd.DataFrame(
        {
            "unique_id": str(store),
            "ds": days,
            "y": store * 4 + 8 * (days.day_of_week >= 5),
            "available_at": days,
            "weight": 1 + (days.day > 20),
        }
    )
    for store in range(1, 5)
]
options = dict(
    as_of="2026-02-01",
    horizon=3,
    strategy="stacked",
    lags=(1, 7),
    sample_weight="weight",
    estimator=LGBMRegressor(max_depth=3, n_estimators=20),
    num_workers=2,
)
ray.init(
    address="local",
    num_cpus=2,
    include_dashboard=False,
    object_store_memory=128 * 1024**2,
)
try:
    model = forecast.fit_ray_lightgbm(map(ray.put, shards), **options)
    forecast.save_regression(model, "ray.falak")
finally:
    ray.shutdown()

os.environ["PYSPARK_PYTHON"] = sys.executable
spark = (
    SparkSession.builder.master("local[2]")
    .appName("store-demand")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)
try:
    data = spark.createDataFrame(pd.concat(shards, ignore_index=True))
    model = forecast.fit_spark_lightgbm(data, **options)
    forecast.save_regression(model, "spark.falak")
finally:
    spark.stop()

for path in ("ray.falak", "spark.falak"):
    restored = forecast.load_regression(path)
    predictions = restored.predict()
    assert len(predictions) == 12
    print(path, predictions)
```

## Define the training window

- Each series ends one step before `as_of`, the first forecast timestamp.
  Start dates can differ. All training releases must precede `as_of`.
  Historical examples use only inputs released at their simulated issue.
  Follow the [pooled input rules](spark-pooled.md) for known covariates,
  static columns, past observations, scaling and weights.
- Ray accepts a [Ray Dataset](ray-pooled.md#fit-from-a-ray-dataset-or-split-histories),
  or pandas frames or object references with each series in exactly one of
  them. Spark accepts a DataFrame. Both group the rows by series.
- `stacked` fits one booster with lead as a feature. `direct` fits one
  booster per lead. `recursive` repeatedly applies a one-step model.
  Use `restored.update(new_rows)` to advance the lag state. Run another
  fit to change the trees.

## Size the job

Use a trusted IPv4 network that allows workers to connect to ephemeral TCP
ports on one another. Reserve one simultaneous CPU slot per worker. Spark
uses a barrier stage. Ray uses a placement group and stops with a clear
error if the CPUs are not free within `timeout` seconds. Each booster needs
at least one eligible row per worker and positive total weight.

Each worker must have room for complete series during preparation and a
share of the numeric examples during training. Workers redistribute rows
round-robin before fitting to mix series across the local histogram bins.
The shared intercept uses the pooled weighted mean. Training examples
use float32. Local feature bins, row order and floating point reduction
order can change the fitted trees across engines or worker counts.

If Ray loses a training process, Falak starts all workers again, up to three
times, and repeats the unfinished booster. The model is the same as without the
loss. Each restart logs a warning.

Use squared error and specify `max_depth` from 1 to 8. Other configurable
parameters are `n_estimators` (1 to 256), `num_leaves` (2 to 256),
`min_child_samples` (1 to 1000), `learning_rate` (positive and at most 1)
and a nonnegative signed 32-bit `random_state`. The learner uses one
thread per worker. Connection timeouts round up to whole minutes.

Spark stops a job when it loses one of several workers that train together.
Falak then starts all workers again, up to three times, and repeats only the
unfinished booster. Each restart logs a warning.
