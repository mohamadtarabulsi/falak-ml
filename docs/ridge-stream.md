# Update pooled Ridge forecasts one delivery at a time

Each store may close its books on a different day. Use
`start_ray_ridge` or `start_spark_ridge` to keep lag buffers on workers
between deliveries. Only send new observations on each update. A store
without updates keeps its previous issue date, reference and forecast.

The same workflow supports a saved [global fit](global.md), a
[Ray fit](ray-pooled.md) or a [Spark fit](spark-pooled.md). Use a numeric,
untransformed Ridge model with the same feature schema across leads.
Initial histories set each series' scale and lag state, even for an ID seen
during training. Updates keep the coefficients and those scales fixed.
Fit again to change them.

## A delivery for one store

Run this setup once, followed by either engine example. A model trained in
January predicts two different stores in March. Only the first receives
two more observations. The second still needs a forecast from March 17.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.linear_model import Ridge

from falak_ml import forecast


def observations(store, first, size):
    days = pd.date_range(first, periods=size)
    return pd.DataFrame(
        {
            "unique_id": store,
            "ds": days,
            "y": 8.0 + days.day + days.day_of_week,
            "available_at": days + pd.Timedelta(5, "h"),
        }
    )


fitted = forecast.fit_regression(
    observations("training", "2026-01-01", 28),
    forecast.regression(Ridge(), scale=True),
    horizon=2,
)
stores = [observations(name, "2026-03-01", 16) for name in ("a", "b")]
delivery = observations("a", "2026-03-17", 2)
```

### Ray

Run `python -m pip install "falak-ml[ray]" pyarrow` for the Parquet example.
Give each series one home shard. Supply the
same shard order on every call and an empty pandas frame for any shard
with no updates. Each input can also be a Ray object reference. Only the
small example results below return to the driver. In production, pass the
references to your next tasks.

```python
import ray


@ray.remote
def write_part(rows, path):
    rows.to_parquet(path, index=False)
    return path


@ray.remote
def read_part(path):
    return pd.read_parquet(path)


ray.init(
    address="local",
    num_cpus=2,
    include_dashboard=False,
    object_store_memory=128 * 1024**2,
)
try:
    initial = forecast.start_ray_ridge(
        [ray.put(frame) for frame in stores], fitted=fitted, max_pending=2
    )
    updated = initial.update([delivery, pd.DataFrame()])
    with TemporaryDirectory() as directory:
        root = Path(directory)
        forecast.save_regression(fitted, root / "model")
        writes = [
            write_part.remote(ref, root / f"{index}.parquet")
            for index, ref in enumerate(updated.checkpoint())
        ]
        paths = ray.get(writes)
        records = [read_part.remote(path) for path in paths]
        saved = forecast.load_regression(root / "model")
        recovered = forecast.start_ray_ridge(records, fitted=saved, resume=True)
        parts = ray.get(recovered.predict(horizon=2))
    assert parts[0].origin.dt.day.tolist() == [19, 19]
    assert parts[1].origin.dt.day.tolist() == [17, 17]
finally:
    ray.shutdown()
```

### Spark

Run `python -m pip install "falak-ml[spark]"` with a supported Java runtime.
Use Spark Classic and the same Python environment on each worker. The input
rows can be repartitioned freely. Workers join new data to cached state by
series ID.

```python
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder.master("local[2]")
    .appName("incremental-ridge")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)
try:
    initial = forecast.start_spark_ridge(
        spark.createDataFrame(pd.concat(stores)), fitted=fitted
    )
    updated = initial.update(spark.createDataFrame(delivery))
    initial.unpersist(blocking=True)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        forecast.save_regression(fitted, root / "model")
        path = str(root / "buffers")
        updated.checkpoint().write.parquet(path)
        updated.unpersist(blocking=True)
        saved = forecast.load_regression(root / "model")
        restored = forecast.start_spark_ridge(
            spark.read.parquet(path), fitted=saved, resume=True
        )
        rows = restored.predict(horizon=2)
        assert rows.select("origin").distinct().count() == 2
        restored.unpersist(blocking=True)
finally:
    spark.stop()
```

## Release checks and recovery

- Each issue date is one frequency step after that series' last observation.
  The first issue must be on or after the fitted origin. Include only
  consecutive observations with targets released strictly before their
  series' new issue date. Omit pending rows. Supply the same static, past
  and known features as in training. Updates reject revisions and new IDs.
- For known inputs, call `updated.predict(horizon=2, future=grid)`.
  Supply a Spark frame or matching Ray shards containing the full known
  grid for every series, starting at its own issue date. Include `unique_id`,
  `ds`, `known_at` and the known columns. Omit `y`. Each `known_at` must
  be strictly earlier than the corresponding issue date. Prediction checks
  on workers surface when consuming the Ray references or Spark rows.
- Assign the return value of `update`. Validation completes before a new
  snapshot is returned. Keep a previous handle to roll back. Release unused
  versions by dropping Ray references or calling Spark's `unpersist()`.
- Spark may recompute from lineage. Keep input files immutable until
  you have written a checkpoint, loaded it and released the old cache.

## Restart from a checkpoint

Save the exact fitted regression once with `save_regression`. After each
successful delivery, call `checkpoint()` once to capture the updated state.
Each row holds one text `unique_id` and one binary `checkpoint` value. The
records preserve each issue date, static inputs, lag values, original
scaling and any running statistics. Restarting from a longer history
instead can change the scale.

Write each snapshot to a fresh durable location. Replace the
temporary directories above with paths visible to all workers. Ray object
references live only for the session. Wait for all writes to succeed before
recording that batch as complete. Read
those files into fresh shards on restart. Keep all records for a snapshot
together and preserve the binary column. Either engine can read the records.

Use `load_regression` and pass the saved rows to `start_ray_ridge` or
`start_spark_ridge` with `resume=True`. Resume checks the model, record
format, checksum, ID uniqueness, snapshot identity and expected series
count. Supply only deliveries after that checkpoint. Checksums detect
accidental damage. Store data in a trusted location with the same access
controls as the original observations. Keep backups to recover from
corrupt or incomplete writes.
