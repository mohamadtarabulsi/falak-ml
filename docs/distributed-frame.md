# Forecast from Dask DataFrames

Use `fit_distributed_frame` when history is already partitioned on a
cluster. Both the training panel and future feature rows can stay on
workers. The fitted model uses the same [portable checkpoint](distributed-fit.md)
as `fit_distributed`.

Install `falak-ml[pooled]` on the client and workers. Save this example as a
Python file and run it from the repository root. It creates a weekend
indicator that was known in advance, fits through March 30, then adds a
week of observations from a second batch. For a shared dataset, replace
`dd.read_csv(...)` with `dd.read_parquet(...)` and select the columns needed
for this fit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import dask.dataframe as dd
import pandas as pd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor

from falak_ml.forecast import distributed_model, load_distributed
from falak_ml.forecast.distributed_frame import fit_distributed_frame


def calendar(rows):
    return rows.assign(
        weekend=(rows.ds.dt.day_of_week >= 5).astype(int),
        known_at="2024-12-31",
    )


def main():
    with TemporaryDirectory() as directory:
        run(Path(directory))


def run(folder):
    with Client(n_workers=2, threads_per_worker=1) as client:
        data = dd.read_csv(
            "examples/daily.csv", parse_dates=["ds"], blocksize=1024
        )
        config = distributed_model(
            client,
            partitions=2,
            estimator=DaskLGBMRegressor(n_estimators=3, verbosity=-1),
        )
        cutoff = pd.Timestamp("2025-03-31")
        original = fit_distributed_frame(
            calendar(data[data.ds < cutoff]),
            config,
            known=["weekend"],
            horizon=3,
            as_of=cutoff,
        )
        original.save(folder / "march.npz")
        saved = load_distributed(folder / "march.npz")
        model = saved.refresh_dask(
            calendar(data[data.ds >= cutoff]),
            config,
            as_of="2025-04-07",
        )
        replayed = saved.resume_dask(
            calendar(data), config, as_of="2025-04-07"
        )
        assert replayed.origin == model.origin
        future = calendar(model.make_future_dask())
        forecasts = model.predict_dask(future=future)
        forecasts.to_parquet(folder / "predictions", write_index=False)
        model.save(folder / "april.npz")

    # Check the six demo rows after shutdown.
    print(pd.read_parquet(folder / "predictions"))


if __name__ == "__main__":
    main()
```

The example uses a temporary directory on one machine. Use a fresh shared
output directory accessible to all workers in a cluster. For large outputs
skip the final read and consume the partitions with `dd.read_parquet`.
Without known features, call
`model.predict_dask()` directly. Keep the same client active until the
output is computed or written. The methods submit tasks immediately.
Validation errors from future rows can surface during computation.

To find gaps before populating future features, pass a Dask DataFrame of
`unique_id` and `ds` to `model.get_missing_future_dask(rows, horizon=3)`.
Workers return missing keys, including every date for an absent series.
Compute or write the result to surface duplicate keys or dates outside the
horizon. Use the key columns for joins because the index may have gaps.
For local data or an offline checkpoint, use `model.get_missing_future(rows,
horizon=3)`. Prediction still checks feature values and release times.

## Choose how to advance

- `saved.refresh_dask(arrivals, config, as_of=cutoff)` returns a new model
  with new trees trained on eligible residuals for each fitted lead. It uses
  the client in `config` and requires the same feature settings. Pass
  [sample_weight](distributed-weights.md) for weighted training.
- `model.update_dask(arrivals, as_of=cutoff)` changes the lag state in place
  with the trees fixed. A validation failure leaves the model unchanged.
  Both methods expect consecutive rows for every fitted ID, starting at
  the previous origin. Supply complete data through the last release.
  Revisions and skipped dates require rebuilding the history.
- `saved.resume_dask(histories, config, as_of=cutoff)` trains additional
  trees on the full history. Provide the original series through at least
  the previous cutoff. Falak checks the last target in original units and
  verifies that all preceding releases were available by the saved origin.
  Earlier revisions cannot be detected from this compact checkpoint.
  Keep an immutable version of the original input for reproducibility.
- `model.subset(["east"])` returns independent state for the selected IDs.
  Pass only their future inputs when predicting on that subset.
- `model.transfer_dask(histories, as_of=cutoff)` returns a separate model
  using the learned trees with fresh lag histories for unseen IDs. Provide
  enough rows to initialize all features. The new origin cannot precede
  the source origin. IDs from earlier models in the same chain remain
  reserved, even after taking a subset or reloading the checkpoint.

For worker updates, transfer or prediction, load with
`load_distributed(path, client=client)` or reuse a model attached to the
running client. Here `cutoff` always means the expected origin of the result.

## What is checked

- Each ID can span partitions and have its own start. Use strings or
  integers consistently across the input. The library checks contiguous
  dates, one observation per ID and date, and a common end. The first
  unobserved date is the forecast origin. An optional `as_of` asserts that
  exact date. Select the training period before calling the fit.
- All targets must be observed. Optional `available_at` must be on or
  after `ds` and strictly before the origin. Known numerical inputs
  require `known_at` strictly before the origin. A historical training
  example also requires the earlier labels and current features to be
  available strictly before its own date.
- Future data must have exactly one row for each expected ID and date,
  all known inputs and `known_at`, and no target column. To supply an
  external future table, pass it directly as `future`. A left join onto
  the generated keys can hide extra rows in an external source.

## Memory and scope

The client collects distinct IDs, origin and training statistics, bounded
lag state per series and tree tables. Each worker must accommodate its
assigned complete series and feature matrices. Partitioning balances the
number of IDs, so very long series can still cause skew. The input is
persisted on workers during the shuffle. LightGBM reductions can differ
slightly across worker layouts.

## When a worker stops

Dask rebuilds the lost rows on another worker. LightGBM cannot finish a fit
without a worker that it started on, so Falak ML starts that fit again, at
most twice. It first waits up to a minute for a replacement, which Dask's
nanny or your cluster manager starts. If no replacement comes, the fit runs
on the workers that are left, or stops with an error if there are none. A
`LocalCluster` gives up on a worker that needs more than 15 seconds to start
again. Dask's setting `distributed.deploy.lost-worker-timeout` changes that.

LightGBM can wait forever for a worker that stopped while they connected.
Falak ML then restarts the waiting worker processes as well. Dask computes
any data they held again.

With as many workers and threads per worker as before, LightGBM gives the
same trees as without the interruption. XGBoost numbers its workers anew,
which can change its trees slightly. LightGBM picks its split points from the
rows on each worker, so another number of workers also gives slightly
different trees. Set `partitions=2` in `distributed_model` to train on two workers of
any larger cluster with the same trees.

If the client itself stops, only saved work is left. See
[resuming a search](distributed-frame-tuning.md) and
[training snapshots](distributed-snapshot.md).

## Saving for later

Call `model.save(path)` to keep the fitted state after the cluster shuts
down. For local prediction, load the file with `load_distributed(path)`.
The file predicts and takes new days on any computer, but it holds no
training rows. To train further on the old rows, keep a
[snapshot folder](distributed-snapshot.md#which-file-does-what) instead.
See [rolling validation on workers](distributed-frame-cv.md) for backtests.
Refresh trains only on arrivals and can give different results from replay.
Both retain the previous trees. If a prediction callback needs to see every
ID at each step, use `model.predict(...)` with client-side future inputs.
Otherwise, supply serializable functions to the workers directly.

```python
def nonnegative(predictions):
    return predictions.clip(lower=0.0)


result = model.predict_dask(future=future, after_predict=nonnegative)
```

Each worker sees its own IDs at one recursive step. `before_predict` takes
and returns a feature DataFrame with the same index and columns.
`after_predict` takes and returns a Series in target units with the same
index. Changes feed the following step's lags. Return finite values and
avoid side effects because a scheduler can retry tasks. Comparisons across
IDs in a hook will depend on how you partition the input.
