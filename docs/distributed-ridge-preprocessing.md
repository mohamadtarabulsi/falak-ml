# Inspect the training data and reuse it for several Ridge fits

Use `preprocess_ray_ridge` or `preprocess_spark_ridge` to check the
examples a pooled Ridge estimator sees before choosing a penalty. Workers
build features once. They return compact weighted QR factors and recent
lag state to the driver. Each call to `fit(alpha=...)` solves the same
training problem for a different positive penalty on the driver.

Run the setup and one engine example. Use
`python -m pip install "falak-ml[ray]"` for [Ray](ray-pooled.md) or
`python -m pip install "falak-ml[spark]"` for [Spark](spark-pooled.md). Spark
needs Java.

## Prepare a small weekly demand example

The first store has a longer history. Both stores finish on March 31.
The observation for March 18 arrives on March 20. Any training example
that needs it earlier must wait.

```python
import pandas as pd

from falak_ml.forecast import ray_pooled, spark_pooled


def store(name, first):
    days = pd.date_range(first, "2026-03-31")
    delay = pd.to_timedelta(2 * (days.day == 18), unit="D")
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": days,
            "y": days.day + 5 * (days.day_of_week < 5),
            "available_at": days + delay,
            "weight": 1.0 + (days.day >= 20),
        }
    )


parts = [store("a", "2026-03-01"), store("b", "2026-03-05")]
options = dict(
    as_of="2026-04-01",
    horizon=3,
    strategy="direct",
    sample_weight="weight",
    scale=True,
)
```

## Inspect a Ray shard

Keep each series in a single shard. A shard can contain multiple complete
series. The driver retrieves just the first small shard in this example.
For large shards, pass the references to another Ray task for inspection.

```python
import ray

ray.init(num_cpus=2, include_dashboard=False)
try:
    refs = [ray.put(part) for part in parts]
    with ray_pooled.preprocess_ray_ridge(refs, **options) as cache:
        print(cache.feature_names, cache.training_rows)
        print(ray.get(cache.to_shards()[0]).head())
        fits = [cache.fit(alpha=a) for a in (0.5, 10)]
finally:
    ray.shutdown()
```

## Inspect a Spark DataFrame

Spark shuffles complete histories together and persists the designs in
memory or on disk. Keep inspection actions inside the context manager.

```python
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder.master("local[2]")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)
try:
    data = spark.createDataFrame(pd.concat(parts))
    with spark_pooled.preprocess_spark_ridge(data, **options) as cache:
        rows = cache.to_frame()
        rows.groupBy("unique_id", "horizon").count().show()
        assert rows.count() == sum(cache.training_rows)
        fits = [cache.fit(alpha=a) for a in (0.5, 10)]
finally:
    spark.stop()
```

## Update each fitted model offline

Each fit has its own prediction state. After the workers shut down,
append newly released observations and forecast three more days.
Updating the lag buffers keeps the fitted coefficients and scaling fixed.

```python
delivery = pd.DataFrame(
    {
        "unique_id": ["a", "b"],
        "ds": pd.Timestamp("2026-04-01"),
        "available_at": pd.Timestamp("2026-04-01"),
        "y": [31, 34],
    }
)
for model in fits:
    next_days = model.update(delivery).predict()
    assert len(next_days) == 6
    print(next_days)
```

## What the cache contains

- `unique_id`, `ds`, `origin` and `horizon` identify each training example.
  `actual` uses observed units and `target` holds the response after optional
  scaling. Only the columns in `feature_names` are estimator inputs.
  Zero-weight examples appear in the rows and contribute no estimator weight.
- Histories must end one step before `as_of`. Supply labels available by
  then. An unreleased tail raises an error. Forecast-origin checks also
  apply to lagged values and the release times of known covariates.
- Recursive training shows one-step rows. Direct training gives one count
  per lead. Stacked training combines all leads in a single estimator.
  Distributed inspection has no global sort order.
- A new issue date, lag design, scale choice or training sample needs a
  fresh cache. Validate penalties on held-out origins using
  [Ray](ray-pooled.md) or [Spark](spark-pooled.md) rolling forecasts.
- Use `with` or call `close()` to unpersist Spark blocks or release the
  cache's Ray references. Save the chosen fitted model with
  `save_regression` for later use. The cache itself is temporary.
