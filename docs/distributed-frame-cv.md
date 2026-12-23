# Backtest a panel on Dask workers

Use `distributed_backtest_frame` to validate one or more pooled LightGBM
models when history is already partitioned. Each refit trains a shared
model across series. Workers keep the rows and forecasts. You can write
the results to Parquet and fetch only a summary.

Install `falak-ml[pooled]` on the driver and workers. Save this example as a
Python file and run it from the repository root. It evaluates three
overlapping weekly forecasts, refits twice, and clips negative demand
before each recursive step. The temporary output is removed on exit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import dask.dataframe as dd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor

from falak_ml.forecast import distributed_backtest_frame
from falak_ml.forecast import distributed_model


def nonnegative(values):
    return values.clip(lower=0.0)


def main():
    with Client(n_workers=2, threads_per_worker=1) as client:
        history = dd.read_csv(
            "examples/daily.csv", parse_dates=["ds"], blocksize=1024
        )
        history = history.assign(
            weekend=(history.ds.dt.day_of_week >= 5).astype(int),
            known_at="2024-12-31",
        )
        tree = distributed_model(
            client,
            partitions=2,
            estimator=DaskLGBMRegressor(
                n_estimators=5, min_child_samples=5, verbosity=-1
            ),
        )
        forecasts = distributed_backtest_frame(
            history,
            {"tree": tree},
            known=["weekend"],
            horizon=7,
            windows=3,
            step=3,
            refit=2,
            after_predict=nonnegative,
            level=0.5,
        )
        errors = (forecasts.actual - forecasts.prediction).abs()
        print("MAE", errors.mean().compute())
        with TemporaryDirectory() as folder:
            forecasts.to_parquet(Path(folder) / "folds", write_index=False)


if __name__ == "__main__":
    main()
```

## What a fold can see

- All IDs must have the same regular observed calendar. An `available_at`
  timestamp equal to or later than the origin delays the entire panel,
  even across partitions. Workers forecast across the gap recursively.
  Only the requested horizon appears in the output. Use `bridge` and
  `train_end` to audit the gap.
- Known numeric features need `known_at` strictly before the origin. An
  optional `sample_weight` column supplies nonnegative training weights
  released with the corresponding targets. The example's MAE weights each
  scored row equally, including overlapping forecasts.
- `refit=True` retrains at every origin. `False` trains once. A positive
  integer trains every such number of origins, starting with the first.
  Between fits, the lag state advances with newly released observations.
  If you set `max_history`, retain enough periods for all those updates.
- `lower` and `upper` use previous errors released strictly before the
  origin for the same ID, model and lead. They are missing until enough
  errors are available. `calibration_window` limits that sample. Use
  `level=None` to skip calibration.

## Cluster boundaries

Use a single client and partition count across models. Execution starts
at the call, one origin at a time. Keep the client running until the
result has been consumed. Workers need room for their complete series,
feature matrices and backtest results. The driver receives IDs, cutoff
schedules, fit summaries, trees, and bounded lag state per series.

[Prediction callbacks](distributed-frame.md) run per group of IDs on
workers, including on bridge steps. Use serializable functions without
side effects. For a callback comparing every ID at once, use
[`distributed_backtest`](distributed-cv.md) on a client-side panel.

LightGBM [assigns feature bins to different workers](https://github.com/microsoft/LightGBM/blob/master/src/io/dataset_loader.cpp#L632-L675).
Changing worker placement can change tree splits and validation scores,
especially if series differ in scale or a worker has few examples
relative to the [minimum leaf size](https://lightgbm.readthedocs.io/en/stable/Parameters.html#min_data_in_leaf).
Try [mixing training rows](distributed-mix.md) to give workers more
representative feature ranges after each fold's release checks.
Keep the validation output to reproduce a score from that run. For
future predictions from a fixed model, save a separate
[checkpoint](distributed-frame.md).
