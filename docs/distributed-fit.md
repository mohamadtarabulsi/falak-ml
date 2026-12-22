# Tune, checkpoint and serve a distributed model

Start with a panel of series on a shared calendar. This example chooses a
tree count using rolling forecasts, evaluates the winner on a later window
and fits the chosen configuration on all available training data. It keeps
the final week aside to demonstrate three ways of ingesting updates.

This walkthrough uses the default LightGBM engine. See
[XGBoost on Dask](distributed-xgboost.md) for weighted training and
portable predictions with an XGBoost estimator.
See [distributed target transforms](distributed-transforms.md) to train on
log changes or seasonal differences and forecast original levels.

Install `falak-ml[pooled]` on the client and workers. Save this block in a Python
file and run it from the repository root. The two worker processes must
be able to reach each other over TCP.

```python
from pathlib import Path

from distributed import Client
from lightgbm.dask import DaskLGBMRegressor
import numpy as np
import pandas as pd

from falak_ml import forecast


def main():
    data = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
    latest = data.ds > data.ds.max() - pd.Timedelta(7, "D")
    history = data.loc[~latest]
    arrivals = data.loc[latest]
    directory = Path("daily-checkpoints")
    with Client(n_workers=2, threads_per_worker=2) as client:
        candidates = {
            f"trees-{count}": forecast.distributed_model(
                client,
                partitions=2,
                scale=True,
                estimator=DaskLGBMRegressor(
                    n_estimators=count, random_state=10, verbosity=-1
                ),
            )
            for count in [5, 15]
        }
        result = forecast.tune_distributed(
            history,
            candidates,
            checkpoint_dir=directory / "forecasts",
            horizon=3,
            windows=2,
            holdout=1,
            fit_best=True,
        )
        print(result.validation)
        print(result.holdout)
        winner = result.best[result.best_model]
        path = result.model_path
        restored = result.fitted
        distributed = restored.predict()

        # Learn from the last week using just the checkpoint and new rows.
        refreshed = restored.refresh(arrivals, winner)
        print(refreshed.origin, refreshed.training_rows, refreshed.n_trees)
        refreshed.save(directory / "refreshed.fv")
        served = refreshed.predict()

        # Alternatively, use all observations through today.
        continued = restored.resume(data, winner)
        continued.save(directory / "continued.fv")
        print(continued.origin, continued.n_trees, continued.predict())

    # Serve both checkpoints after shutting down the cluster.
    laptop = forecast.load_distributed(directory / "refreshed.fv").to_local()
    pd.testing.assert_frame_equal(laptop.predict(), served, check_exact=True)
    local = forecast.load_distributed(path).to_local()
    np.testing.assert_allclose(
        distributed["prediction"], local.predict()["prediction"]
    )

    # Alternatively, keep the original model and advance only its lag state.
    live = forecast.incremental_regression(local)
    live.update(arrivals.loc[arrivals.unique_id == "east"])
    print(live.origins)
    print(live.predict(ids=["east"]))
    live.update(arrivals.loc[arrivals.unique_id == "west"])
    forecast.save_regression(live.snapshot(), directory / "updated.fv")


if __name__ == "__main__":
    main()
```

## Compare series with different units

A series selling thousands of units a day can dominate squared error when
another sells only a few. The example sets `scale=True` to give the model
standardized targets. The default `scale=False` keeps the original units.
Try both settings on held-out windows using the metric you care about.
The forecast cache keeps the two configurations separate.

At every fit, each worker computes the mean and population standard
deviation of each series using only the history released before that
origin. Constant series use a divisor of one. This happens before making
lags, rolling statistics and exponentially weighted means. Sample weights
affect the training loss only. Calendar and known inputs keep their original
values. A `before_predict` callback sees the inputs used by the learner.
The `after_predict` callback, predictions, references and interval bounds
all use the original target units.

Checkpoints retain the statistics. A prediction, `update` or `refresh` keeps
them fixed, including when cross-validation reuses a fit. A full-history
`resume` recomputes them before evaluating the old trees and fitting the
next block. Use the original `scale` setting for both `refresh` and `resume`.
A transfer to new IDs computes each series' statistics from its own
released history.

## Recover from interruptions

Run the search again with the same checkpoint directory and an active
client. Each completed forecast is written atomically on the **client**.
An interruption midway through a fit requires repeating that fit. Completed
forecasts survive process restarts. Falak checks dimensions, a checksum
and finite values before reuse. Incomplete or invalid records are rebuilt.
Fewer workers can choose other trees. A forecast made while a worker was
replaced is therefore made once more. If a worker left for good or joined,
the forecast counts for that search but is not saved.

The cache key covers the visible training history, historical release
metadata, forecast dates and known inputs, model settings, software versions,
partitions and worker thread counts. A new scheduler address alone keeps
the cache valid. Unreleased labels never enter training. Changing a held-out
actual still changes the score because Falak recomputes metrics from the
supplied outcomes on each invocation. If that label later becomes a training
input, its corrected value invalidates the corresponding forecast.

Set `fit_best=True` to train the winner after scoring, including the
holdout observations. The final fit respects `max_history` and uses only
labeled rows. Every target must have been released strictly before the next
forecast origin. Trim any unpublished target suffix first. Use the holdout
scores above to assess the model before this final fit.

The result includes the live `fitted` model and its portable `model_path`.
If the last fit fails, rerunning the same search reuses the completed
forecasts and retries the final fit. A completed fit has its own atomic
checkpoint keyed to the training inputs and horizon. Changing even the
last training label invalidates that checkpoint. A matching retry restores
the model on the new client. You can also copy just the archive and run
`forecast.load_distributed(path).predict()` offline. Supply `future=` for
models with known covariates. By default the search stops after scoring
and both fields are `None`.

Use named `distributed_model` candidates or a fixed `forecast.grid` with plain
estimator settings. Time limits, callable objectives and adaptive searches
cannot be resumed. Keep the directory private and use one search writer at a
time. Checksums detect corruption and cannot establish who wrote a file.
Choose a new directory when changing local code or worker environments
without changing package versions. Remove obsolete entries when finished.

## Choose how to update a model

- `FittedDistributed.update(rows)` advances every ID together without
  retraining. `forecast.incremental_regression(model.to_local())` lets series
  arrive separately. Each batch must begin at that series' forecast origin,
  contain contiguous dates and have all labels released before its new
  origin. Omitted series retain their prior state.
- `live.add(history)` initializes unseen IDs with enough contiguous history
  for the fitted lags. Their origins must be on or after the original fit.
  Call `live.make_future_dataframe()` to build the next dates for each ID.
  For known regressors, supply their values and `known_at` in
  `live.predict(future=...)`. Use `live.snapshot(ids=...)` for any set of
  series sharing an origin, and save each origin separately if needed.
- `model.refresh(rows, config)` learns from just the new rows and returns a
  new model. Keep the existing feature settings and supply a running client
  in `config`. A checkpoint loaded offline can use a different cluster.
  Send every fitted ID from `model.origin` through a common end date on the
  original calendar. Do this before calling `update` on those rows. Save the
  result to a new path so the original checkpoint stays available for retry.
- `model.resume(history, config)` fits another boosting block against the
  prior model's residuals at each fitted lead using full histories through
  the same or a later date. Keep the IDs, calendar, covariate schema and
  lag features unchanged. This creates a new model and leaves the
  checkpoint intact. A new block fitted to residuals can produce a
  different forecast from uninterrupted training. Compare continuation and
  refitting on subsequent windows before deploying either.

## What a refresh learns

Workers start from the saved lags and exponentially weighted means. For
each new date they predict each fitted lead with the old trees, then
advance the state using the actual observation. The new trees learn the
difference between each eligible actual and prediction. The learner never
needs to load earlier observations from disk. `training_rows` counts only
the latest block. With LightGBM, small batches may only adjust the
intercept. A single training row requires the default
`boost_from_average=True` in LightGBM.

Include `available_at` for delayed labels. Otherwise each target is
assumed available before the next period. For an example issued at `ds`,
all prior labels for that ID and the target date's known features must
have been released strictly before `ds`. A label released on Wednesday for
Monday blocks both Tuesday's and Wednesday's examples. Thursday may use
the complete prefix. When the model uses known features, include them and
`known_at` on every row.

All labels and inputs must be released before the new origin, and at least
one example must qualify for every trained lead. If either check fails,
wait for releases and retry with a longer batch from the same origin.
Overlaps, gaps and previously processed dates are rejected. To correct a
historical observation, refit from corrected history or refresh from a
checkpoint preceding the revision.

## Scope

The reusable fit supports recursive and [direct](distributed-direct.md)
squared-error regression with numerical splits. Both LightGBM and XGBoost
can recover a completed search and its fitted winner. Keep the engine fixed
for `refresh` and `resume`. [XGBoost](distributed-xgboost.md) supports at
most 256 trees per lead across all rounds. Fitting permits different
start dates and a common end date. Search uses aligned histories. The panel,
context, fitted trees and prediction grids must fit in client memory.
Expanded lag matrices and tree training run on workers. Partitioning and
scheduling can change floating-point reductions between fits. A saved model
uses the same numerical tree tables on the client or workers.

See [distributed training](forecast-pooled.md) for cluster setup and
[saved regressions](persistence.md) for file formats and supported models.
