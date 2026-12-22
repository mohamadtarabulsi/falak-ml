# Compare training schedules on Dask

A weekly fit and a daily forecast can share one model. Set `step=1` and
`refit=7` to train on the first origin and every seventh origin thereafter.
The same trees see updated lag values as observations arrive. Use
`refit=False` to train once or `refit=True` to train at every origin.

Install `falak-ml[pooled]` on the client and workers. Save this example as a
Python file and run it from the repository root. The workers need TCP
access to each other. The example uses a short schedule to compare
forecasts for the next two days across three overlapping windows.

```python
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor

from falak_ml import forecast
from falak_ml.forecast.distributed_cv import distributed_backtest


def nonnegative(predictions):
    return predictions.clip(lower=0)


def main():
    with Client(n_workers=2, threads_per_worker=2) as client:
        trees = forecast.distributed_model(
            client,
            partitions=2,
            estimator=DaskLGBMRegressor(n_estimators=3, verbosity=-1),
        )
        rows = distributed_backtest(
            "examples/daily.csv",
            {"trees": trees},
            horizon=2,
            windows=3,
            step=1,
            refit=2,
            level=0.5,
            after_predict=nonnegative,
        )
    print(forecast.scores(rows, by=["horizon"]))


if __name__ == "__main__":
    main()
```

The client checks a regular, aligned panel and dispatches complete
series to Dask workers. Each refit trains one global squared-error
LightGBM model per configuration. The input and forecasts must fit in
client memory. See [distributed fitting](distributed-fit.md) for saving
models and forecasting from a laptop.

## Compare the same folds

Use the same `windows`, `step`, `horizon` and `max_history` as in
[local regression validation](regression-cv.md). Between fits, retain
enough history for every newly released value, including any backlog.
`max_history` limits training rows per series at refits. It does not
reset an existing model's running lag features between refits.

A target must have `available_at` strictly before the forecast origin.
If one series is late, the forecast starts at the first unpublished date
for all series. Only scored steps appear in `rows`. Known covariates
listed in `known` need a `known_at` earlier than the forecast origin,
including on dates that bridge a release delay. Interval calibration
uses previously released forecast errors. Inspect `n_intervals` before
comparing coverage, since early windows can lack calibration data. Use
`level=None` to skip calibration.

## Control recursive predictions

`distributed_backtest` and a fitted distributed model's `predict` accept
both hooks. Each hook sees all IDs once per recursive step per model,
including steps before the first scored date. Its index has levels
`unique_id`, `ds` and `horizon`. The hook horizon counts from the first
predicted date, including the bridge.

- `before_predict` receives a feature DataFrame. Return finite numeric
  values with the same columns and index in the same order.
- `after_predict` receives a Series in target units. Return finite values
  with the same index. They feed the next step's lags.

Without hooks, connected models predict on workers. With either hook,
prediction runs on the client so callbacks can compare series together.
Keep future labels out of callback closures. A model loaded without a
client predicts locally with or without hooks.
