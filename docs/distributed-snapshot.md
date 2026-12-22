# Restart Dask training with the original observations

A compact model can forecast on a laptop. To add trees later using the
*same* old observations, save a snapshot. Each worker writes the released
history for its series to Parquet. Falak trains from those files and saves
the fitted model beside them. Loading a snapshot on another cluster checks
the files before exposing the histories as a Dask DataFrame.

## Which file does what

| You keep | It holds | Good for | Not enough for |
| --- | --- | --- | --- |
| One model file, from `model.save(path)` or `model.falak` in a snapshot | Trees, the last values each series needs, scales and the origin. No other rows | Predicting anywhere, also on a laptop with only `falak-ml[forecast]` and without Dask or LightGBM. `update` with new days. Adding trees from **new** rows with `refresh_dask` on a cluster | Training again on the old rows |
| A snapshot folder, from `fit_distributed_snapshot` | The model file, every training row and a manifest with checksums | All of the above, plus `resume`, which adds trees using the old and the new rows on any cluster | |
| A search folder, from `checkpoint_dir` | One small file of scores per finished candidate | Going on with a [stopped search](distributed-frame-tuning.md) | Predicting or training. Save the winner separately |

`load_distributed` and `load_distributed_snapshot` do not run code from a
file. A model file that holds Python objects stays closed unless you pass
`trusted=True` to `load_distributed`. `model.save(path, data_only=True)`
raises an error instead of writing one. See [saved files](persistence.md).
Adding trees always needs a Dask client, a recipe with the same features
and the `pooled` extra.

## Run it

Install `falak-ml[pooled]` on the driver and all workers. Run this example from
the repository root. It closes the first cluster, uses the compact model
offline, then advances one day with fixed trees on a fresh cluster.
Finally it adds trees using just the remaining six days as labels.
The temporary directories here are visible to both local workers.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import dask.dataframe as dd
import pandas as pd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor

from falak_ml.forecast import (
    distributed_model,
    fit_distributed_snapshot,
    load_distributed,
    load_distributed_snapshot,
)


def recipe(client):
    return distributed_model(
        client,
        scale=True,
        estimator=DaskLGBMRegressor(
            n_estimators=5, min_child_samples=3, verbosity=-1
        ),
    )


def main(folder):
    panel = dd.read_csv(
        "examples/daily.csv", parse_dates=["ds"], blocksize=1024
    )
    boundary = pd.Timestamp("2025-03-31")
    first = folder / "march"
    second = folder / "april-01"
    third = folder / "april-07"
    with Client(n_workers=2, threads_per_worker=1) as client:
        fitted = fit_distributed_snapshot(
            panel[panel.ds < boundary],
            recipe(client),
            path=first,
            as_of=boundary,
        )
        expected = fitted.predict(7)

    offline = load_distributed(first / "model.falak")
    pd.testing.assert_frame_equal(expected, offline.predict(7))

    with Client(n_workers=2, threads_per_worker=1) as client:
        saved = load_distributed_snapshot(first, client=client)
        print(saved.history.groupby("unique_id").size().compute())
        advanced = saved.update(
            panel[panel.ds == boundary],
            path=second,
            as_of="2025-04-01",
        )
        assert advanced.n_trees == saved.fitted.n_trees
        daily = load_distributed_snapshot(second, client=client)
        updated = daily.refresh(
            panel[panel.ds > boundary],
            recipe(client),
            path=third,
            as_of="2025-04-07",
        )
        assert updated.n_trees > saved.fitted.n_trees
        expected = updated.predict(7)

    portable = load_distributed(third / "model.falak")
    pd.testing.assert_frame_equal(expected, portable.predict(7))
    print(expected)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        main(Path(directory))
```

## Choose how to use new observations

Each method returns a new forecaster and writes a complete snapshot. Load
the new directory to continue from that generation. Calling another method
on the original snapshot starts from its saved files, even if you updated
its in-memory `fitted` forecaster separately.

| Method | When to use it | Rows used as training labels |
| --- | --- | --- |
| `saved.update(rows, path=folder)` | Keep the trees and advance the lag and transform state | None |
| `saved.refresh(rows, recipe(client), path=folder)` | Add trees focused on recent data | New observations only |
| `saved.resume(rows, recipe(client), path=folder)` | Add trees using a longer training sample | Full saved history plus new observations |

For both training methods use a compatible boosting recipe and set its
estimator count to the number of extra rounds. For a short batch with too
few labels for a direct lead, use `update` and later `resume` to include
those rows in training. A later `refresh` only trains on its own arrivals.

## What survives a restart

- Use a **new directory per generation**, visible at the same absolute
  path to every worker and the driver. Use trusted, immutable storage
  supporting exclusive file creation and atomic rename. This workflow
  does not implement object-store transactions.
- If a worker stops while the histories are written, Dask writes its file
  again on another worker. Training then waits up to a minute for a
  replacement, so that the trees stay the same.
- Histories include normalized string IDs, dates, targets, release times,
  requested known features with `known_at`, static attributes, and the
  named weight if used.
  An omitted `available_at` defaults to `ds`. Unused input columns stay out
  of the files. Protect the directory as training data.
- The driver writes `manifest.json` last, after checking the fitted model
  against the series and cutoff. A failed write can leave files behind.
  Without a manifest, the generation is incomplete. Retry in a fresh
  directory using the last completed generation. Checksums detect
  corruption but cannot authenticate a replaced manifest.
- For inference alone, copy `model.falak` to the destination. To resume,
  copy the full directory. Loading verifies the model and every shard.
  Histories stay on workers until explicitly collected. Keep the cluster
  running while using the Dask frame.
- Append contiguous rows for **every** original ID from the previous
  origin, including the same covariates and weight column. All targets
  and known features must be released strictly before the new origin.
  Every method rereads the verified files and writes a full new generation,
  even when training on arrivals alone. Budget storage and I/O for both
  copies. Refit to incorporate revisions.
- The [continuation rules](distributed-frame.md) for `update_dask`,
  `refresh_dask` and `resume_dask` also apply here. A crash within a
  boosting round still requires rerunning that generation.
