# Weight observations during Dask training

Use `sample_weight` to name a column that controls how much each target
contributes to the squared-error objective. For example, give weekend
observations extra weight if missed weekend demand costs more. The column
is used during training only. No weights are needed to predict.

Install `falak-ml[pooled]` on the client and workers. Save this example as a
Python file in the repository root and run it from there.

```python
import pandas as pd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor

from falak_ml.forecast import (
    distributed_backtest,
    distributed_model,
    fit_distributed,
)


def main():
    data = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
    data["cost"] = data.ds.dt.day_of_week.ge(5).map({False: 1.0, True: 3.0})
    with Client(n_workers=2, threads_per_worker=1) as client:
        model = distributed_model(
            client,
            estimator=DaskLGBMRegressor(n_estimators=3, verbosity=-1),
        )
        folds = distributed_backtest(
            data,
            {"weekend": model},
            horizon=2,
            windows=2,
            sample_weight="cost",
        )
        print(folds[["unique_id", "ds", "prediction"]])
        new = data.ds > data.ds.max() - pd.Timedelta(7, "D")
        fit = fit_distributed(data[~new], model, sample_weight="cost")
        updated = fit.refresh(data[new], model, sample_weight="cost")
    print(updated.to_local().predict())


if __name__ == "__main__":
    main()
```

## What the weights change

- Both `fit_distributed` and [`fit_distributed_frame`](distributed-frame.md)
  pair weights with targets by `unique_id` and `ds`. Supply finite,
  nonnegative numbers in a separate column. LightGBM stores weights
  in single precision, so positive training weights must fit that range.
- A zero-weight target still contributes to later lags once released.
  It does not enter the objective or the count in `training_rows`.
  At least one eligible training example must have positive weight.
- [`distributed_backtest`](distributed-cv.md) uses only the released
  training window on refits. Use weights known when each target was
  released. A weight derived from subsequent sales would leak information.
  Scoring and interval calibration remain unweighted.
- For [checkpoint continuation](distributed-fit.md), pass the column name
  again on each `refresh` or `resume` call. New trees fit weighted residuals
  on the arriving batch or full history respectively. Existing trees stay
  fixed. Omitting `sample_weight` gives each eligible example equal weight.
