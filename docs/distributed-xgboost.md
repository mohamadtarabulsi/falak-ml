# Train XGBoost on Dask and forecast offline

Pass `xgboost.dask.DaskXGBRegressor` to `forecast.distributed_model`.
LightGBM remains the default. Install the pooled extra and one XGBoost
distribution on the client and every worker. From the repository root,
the CPU build can be installed with

```sh
python -m pip install "falak-ml[pooled]" 'xgboost-cpu>=3,<4'
```

The standard `xgboost>=3,<4` distribution also works on CPU. Save the
following example in a Python file and run it from the repository root.
It estimates weekend demand with extra weight on weekend observations.
The last prediction runs after both worker processes have stopped.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from distributed import Client
from xgboost.dask import DaskXGBRegressor

from falak_ml import forecast


def main(directory):
    data = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
    data["weight"] = 1 + 2 * data.ds.dt.day_of_week.ge(5)
    path = Path(directory) / "weekend.fv"
    with Client(n_workers=2, threads_per_worker=1) as client:
        model = forecast.distributed_model(
            client,
            estimator=DaskXGBRegressor(
                n_estimators=12, max_depth=3, random_state=7
            ),
            scale=True,
        )
        folds = forecast.distributed_backtest(
            data,
            {"weekend": model},
            horizon=3,
            windows=2,
            sample_weight="weight",
        )
        print(folds[["unique_id", "ds", "prediction"]].head())
        recent = data.ds > data.ds.max() - pd.Timedelta(7, "D")
        fitted = forecast.fit_distributed(
            data[~recent], model, horizon=3, sample_weight="weight"
        )
        updated = fitted.refresh(data[recent], model, sample_weight="weight")
        assert updated.n_trees == 24
        updated.save(path)
        expected = updated.to_local().predict()

    forecast_frame = forecast.load_distributed(path).predict()
    pd.testing.assert_frame_equal(forecast_frame, expected)
    print(forecast_frame)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(folder)
```

Pass a durable directory to `main` to keep the checkpoint. Copy the file to
a machine with Falak's `forecast` extra for local predictions. The archive
stores numerical splits, leaves and fitted feature state. It preserves
XGBoost's single-precision split and accumulation rules. Loading for local
prediction requires no Dask runtime or XGBoost installation.

## Compare recipes and handle new data

- Use the same model in [distributed tuning](distributed-fit.md) or
  [worker-side cross-validation](distributed-frame-cv.md). The tuning cache
  distinguishes XGBoost versions and training settings. Compare forecasts
  on identical folds. Worker partitioning can affect histogram boundaries
  and floating-point sums, even with the same seed.
- [Sample weights](distributed-weights.md) affect the fitted loss.
  A zero-weight observation can still supply lag features after release.
  Set `available_at` for delayed labels. The release check runs before
  supervised rows are sent to XGBoost.
- Use `fitted.update(arrivals)` to advance history with the fitted trees.
  To learn from new labels, use [refresh](distributed-fit.md#what-a-refresh-learns)
  or `refresh_dask` for a contiguous batch. Use `resume` with full history.
  A loaded checkpoint works with a new client and matching XGBoost recipe.

Each continuation fits a fresh block of trees to released forecast errors.
Falak sets its base score to zero, keeps the initial intercept and evaluates
all trees in order. This differs from restoring XGBoost's internal training
state. Keep the same engine throughout. There is room for 256 trees in total
per fitted lead, including the initial fit. For example, after two rounds
of 100 trees you can add at most 56 trees before starting a fresh model.
For [direct forecasts](distributed-direct.md), every fitted lead must have
enough eligible rows for the correction.

## Supported XGBoost settings

Falak trains numerical CPU histogram trees with squared error, one thread
per worker process by default and NaN as the missing value. Use
`threads_per_worker=1` as above to limit Dask's thread allocation.
Use `DaskXGBRegressor` for boosting or `DaskXGBRFRegressor` for
[random forests](distributed-forests.md). Falak rejects other objectives,
GPU, custom callbacks on the estimator and unsupported parameters before
training. The defaults below apply to boosting.

| Setting | Default | Accepted values |
| --- | --- | --- |
| `n_estimators` | 100 | 1–256 |
| `max_depth` | 6 | 1–8 |
| `learning_rate` | 0.3 | Greater than 0 and at most 1 |
| `min_child_weight` | 1 | Greater than 0 and at most 100 |
| `subsample` | 1 | Greater than 0 and at most 1 |
| `random_state` | 0 | Integer between 0 and 4294967295 |
| `verbosity` | 0 | 0–3 |
