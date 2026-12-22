# Select a model on Dask workers

Use `tune_distributed_frame` for a Dask DataFrame that cannot fit on the
driver. It partitions by series once and reuses those worker shards for
validation and the later holdout. Predictions stay on the workers. Only
the winning recipe is fitted on the held-out dates.

Install `falak-ml[pooled]` on the workers and client, then run this file from
the repository root. The example reserves the final forecast origin
for testing. It compares two tree sizes on earlier dates and refits
the winner on all available history for deployment.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import dask.dataframe as dd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor

from falak_ml.forecast import (
    distributed_model,
    fit_distributed_frame,
    tune_distributed_frame,
)


def main(folder):
    with Client(n_workers=2, threads_per_worker=1) as client:
        panel = dd.read_csv(
            "examples/daily.csv", parse_dates=["ds"], blocksize=1024
        )
        models = {
            f"leaves-{leaves}": distributed_model(
                client,
                estimator=DaskLGBMRegressor(
                    num_leaves=leaves, n_estimators=5, verbosity=-1
                ),
            )
            for leaves in (2, 5)
        }
        options = dict(
            checkpoint_dir=folder / "trials",
            horizon=3,
            step=2,
            windows=2,
            holdout=1,
        )
        first = tune_distributed_frame(panel, models, **options)
        assert not first.resumed
        result = tune_distributed_frame(
            panel, models, metric="smape", **options
        )
        assert result.resumed == tuple(models)
        print(result.cutoff, result.best_model)
        print(result.validation)
        print(result.holdout)
        assert result.holdout["n"].iat[0] == 6
        result.predictions.to_parquet(str(folder / "holdout"))
        fitted = fit_distributed_frame(
            panel, result.best[result.best_model], horizon=3
        )
        fitted.save(folder / "winner.npz")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        main(Path(directory))
```

The temporary directory is deleted on exit. For a multi-host cluster,
write the Parquet dataset to storage that all workers can reach. Save
the portable model to a durable path on the client.

## Resume an interrupted search

Choose a durable, trusted directory on the client for `checkpoint_dir`.
Restart the client and workers if needed, rebuild the candidate recipes
with the new client and repeat the call with the same directory. Each
completed candidate saves one small file with validation counts and mean
errors. An interrupted candidate starts again at its first validation fold.
Missing or corrupt entries trigger a fresh fit. `result.resumed` lists
the candidate names whose scores came from disk.

A stopped worker does not end the search. The interrupted fit starts again,
as [described here](distributed-frame.md#when-a-worker-stops). If a worker
was replaced during a candidate or during the held-out block, that step runs
once more, because fewer workers can choose slightly different trees. The
answer is then the same as without the failure. If no replacement comes
within a minute, the scores count for this search but are not saved. They
must not come back later as scores of the full cluster.

Workers perform an extra pass over validation windows to check release
times and fingerprint the inputs. Cache keys cover the candidate name
and recipe, package versions, worker thread counts, shard layout, fold
settings, visible inputs and eligible labels. Changing the ranking metric
or direction penalty can reuse scores. Changes confined to the holdout
outcomes leave selection intact. The winner always runs on fresh holdout
data. Pick the ranking rule before reviewing holdout performance.

The trial files omit fitted models, individual targets and forecasts.
For offline prediction, save the fitted winner as shown above. To resume
training with the original observations, [save a snapshot](distributed-snapshot.md).
Leave `checkpoint_dir` unset to skip the extra pass and trial files.

## How the ranking works

- The first holdout origin is `cutoff`. Workers discard validation outcomes
  with `available_at >= cutoff` before calculating scores. For instantaneous
  observations `available_at` defaults to `ds`. In this example the last
  validation forecast overlaps the holdout and drops one lead per series.
  Selection fails if no eligible outcomes remain.
- Every eligible forecast counts once. The client combines worker means
  using forecast counts, including for unequal partitions. Set
  `sample_weight` to a training weight column without changing scoring.
  Each worker sends counts and means per candidate. The client also needs
  series IDs, fold dates, fitted trees and recent lag values.
- MAE uses the original units. SMAPE ranges from 0 to 200. Choose
  `direction=True` to minimize the fraction of direction errors first,
  or `direction_penalty=0.5` to add half a metric unit for each miss
  before averaging. Exact ties favor the first model supplied.
- The winner starts a fresh fit at the first holdout origin. Within each
  block, `refit=False` keeps the weights fixed as new observations arrive.
  The holdout scores include all eventual outcomes.
- Use one Dask client and one partition count for all candidates.
  [Partitioned validation](distributed-frame-cv.md) explains the input
  requirements. For checkpointing completed search folds on a panel
  held in client memory, use [distributed tuning](distributed-fit.md).
