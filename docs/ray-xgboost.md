# Train a shared XGBoost forecast on Ray

Use `fit_ray_xgboost` to pool related histories across Ray workers and
save a small model for offline forecasts. The workers build training rows,
then cooperate on one tree ensemble per fit. The driver receives the trees,
row counts and bounded history per series.

## Train on two workers

Run `python -m pip install "falak-ml[ray]" 'xgboost-cpu>=3.2,<4'` on every
node. Use identical versions of Python and the packages throughout. Run this
example from a fresh directory on a machine with two free CPUs. On a running
cluster, use your existing Ray session and pass object references from your
data loading tasks.

```python
import pandas as pd
import ray
from xgboost import XGBRegressor

from falak_ml import forecast

ray.init(
    address="local",
    num_cpus=2,
    include_dashboard=False,
    object_store_memory=128 * 1024**2,
)
try:
    shards = []
    for key, base in [("north", 10), ("south", 30)]:
        history = pd.DataFrame(
            {
                "unique_id": key,
                "ds": pd.date_range("2026-03-01", periods=31),
                "y": [base + i % 7 for i in range(31)],
            }
        )
        shards.append(ray.put(history))

    options = dict(
        as_of="2026-04-01",
        horizon=2,
        strategy="direct",
        estimator=XGBRegressor(n_estimators=4, max_depth=2),
        num_workers=2,
        checkpoint="sales.rounds",
        checkpoint_every=2,
    )
    fitted = forecast.fit_ray_xgboost(shards, **options)
    resumed = forecast.fit_ray_xgboost(shards, resume=True, **options)
    pd.testing.assert_frame_equal(fitted.predict(), resumed.predict())
    forecast.save_regression(resumed, "sales.falak")
finally:
    ray.shutdown()
```

This trains two shared ensembles. One predicts April 1 and the other
predicts April 2. Choose `strategy="stacked"` to learn both horizons
with the lead as a feature. The default `"recursive"` trains a one-step
model and uses its predictions for subsequent steps.

## Restart after a worker or driver failure

If Ray loses a training process, Falak starts all workers again and goes on
from the last completed batch, up to three times. It logs a warning each time.
Without `checkpoint`, a batch is one whole booster. Ray itself repeats lost
preprocessing and prediction tasks. The result is the same as without the loss.

A checkpoint file also covers the loss of the driver. The first fit
creates `sales.rounds` on the driver. Every two rounds of each booster,
Falak waits for every worker to finish before publishing the updated
file. If the job fails, start Ray again if needed, rebuild `shards` and
`options`, then run just the `resume=True` call and save the result. If
no batch completed, run the initial fit again.

Falak repeats preprocessing and checks the ordered input summaries,
forecast settings, worker count and XGBoost version. Keep the same data,
shard order and software versions. The rows inside a shard may change
places, so you can read a Ray Dataset again. Workers skip completed
leads and use the last saved trees as the starting predictions for the
remaining rounds. The example resumes a finished run, so no further
trees are trained.

- Use a fresh file per job in a trusted directory on a filesystem that
  supports hard links and atomic replacement. Use one writer per file.
  The 128 MiB limit covers all saved trees. A checksum detects corruption.
- Checkpointing requires `subsample=1`. The default interval is ten
  rounds. Smaller intervals reduce repeated work after an interruption
  and add collective setup, prediction and disk I/O per batch. Omit
  `checkpoint` for one collective per booster without a recovery file.
- Archive the returned model with `save_regression` for offline use.
  Checkpoints contain numeric trees and input fingerprints. They require
  the original histories to reconstruct the forecasting context.

## Predict offline

Copy the archive to a machine with the same Falak version and the
`forecast` extra. Ray and XGBoost are optional for this step.

```python
from falak_ml import forecast

model = forecast.load_regression("sales.falak")
prediction = model.predict()
assert len(prediction) == 4
print(prediction)
```

Call `model.update(new_rows)` to roll the context forward with the trees
held fixed. To learn new trees, train again on the updated histories.

## Prepare the data and size the job

- Pass a Ray Dataset, or pandas frames or Ray references to them with each
  series in one shard. A Dataset may split a series over its blocks. Series
  can start on different dates and must all end one period before `as_of`.
  Supply `available_at` in every shard if releases are delayed. All inputs
  must be released before `as_of`. Falak also checks lag and feature
  availability at each historical forecast origin.
- Use the same `known`, `past`, `static`, `scale` and `sample_weight`
  options as [pooled Ridge](ray-pooled.md). Weights follow the target
  timestamp. Keep inputs within the finite float32 range.
- Provide at least one shard with eligible rows per worker for each
  booster. Falak balances whole shards by training row count. Grouping
  similarly sized series helps keep the load even. `max_pending` bounds
  concurrent preprocessing tasks. The Ray object store holds the prepared
  shards, and each actor needs memory for its assigned shards and a dense
  training matrix.
- Reserve one CPU per worker and allow the workers to connect directly to
  each other and the XGBoost tracker on the first worker. `timeout` limits
  each scheduling or training phase in seconds. A fit that gets no free CPUs
  in that time stops and says how many it needs. After three restarts the driver
  reports a worker failure to the caller. Supply a checkpoint to resume manually.
- The estimator template supports CPU histogram trees and squared error,
  up to 256 trees of depth 1 through 8, plus `learning_rate`,
  `min_child_weight`, `subsample` and `random_state`. Partitioning and
  distributed histogram construction can change splits relative to a
  single-machine fit.
