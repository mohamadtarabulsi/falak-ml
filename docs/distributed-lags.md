# Train with seasonal and expanding statistics on Dask

Use `distributed_lag_model` when a plain lag misses a pattern in the history.
For daily demand, the mean of the last three Mondays can complement the
trailing week and an exponentially weighted measure of recent demand.
Workers build the same features as [lag_regression](pooled-lags.md).
The estimator, publication checks and target transforms follow the
[distributed training workflow](distributed-fit.md). For other engines,
see [shared lag models on Ray and Spark](distributed-worker-lags.md).

## Inspect rows, fit and refresh

Run `python -m pip install "falak-ml[pooled]"`. Save this example as a Python
script and run it under the usual main guard so Dask can start two local
processes.

```python
import dask.dataframe as dd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor
import numpy as np
import pandas as pd

from falak_ml.forecast import distributed_lag_model, preprocess_distributed


def main():
    day = np.tile(np.arange(75), 2)
    panel = pd.DataFrame(
        {
            "unique_id": np.repeat(["north", "south"], 75),
            "ds": pd.Timestamp("2025-01-01") + pd.to_timedelta(day, unit="D"),
            "y": 60 + (day % 7) * 5 + day / 10 + np.repeat([0, 12], 75),
        }
    )
    history = dd.from_pandas(panel[day < 70], npartitions=4)
    arrivals = dd.from_pandas(panel[day >= 70], npartitions=2)
    with Client(n_workers=2, threads_per_worker=1, processes=True) as client:
        recipe = distributed_lag_model(
            client,
            estimator=DaskLGBMRegressor(n_estimators=8, verbosity=-1),
            lags=(1, 7),
            rolling=(7,),
            seasonal=((7, 3),),
            statistics=("mean", "std"),
            expanding=True,
            ewm=0.25,
            scale=True,
        )
        with preprocess_distributed(history, recipe, horizon=3) as prepared:
            print(prepared.feature_names)
            print(prepared.to_frame().head(2))
            fitted = prepared.fit()
        extended = fitted.refresh_dask(arrivals, recipe)
        offline = extended.to_local()
    forecast = offline.predict()
    assert len(forecast) == 6
    print(forecast)


if __name__ == "__main__":
    main()
```

The first forecast period is day 70. Five contiguous observations per series
advance the next issue date to day 75. Refresh adds trees using eligible
arrivals and preserves the previous fit. The local copy can predict after
the scheduler closes. Save the distributed fit before disconnecting to
[continue training later](distributed-fit.md).

## How windows advance

- With `offset=1`, a trailing seven-day window ends yesterday. The seasonal
  window `(7, 3)` uses values 7, 14 and 21 days before the target for lead one.
  A larger offset shifts summaries in periods or in seasons for seasonal
  windows. Individual lags retain their own offsets.
- For direct forecasts use `strategy="direct"` and pass the requested leads,
  such as `horizon=(1, 7)`, to preprocessing. Each lead uses history available
  at its forecast origin. Recursive forecasts feed predictions into the
  running statistics.
- Standard deviation uses the sample convention. Quantiles require fixed
  windows. Exponential means start at the first observation. Scaling uses
  released training history and stays fixed on refresh. Statistics update
  from the saved lag buffer and running state without replaying the series.
- Give the same feature configuration to a refresh. Use full histories to
  retrain when revising earlier observations. All IDs need sufficient
  released history for the longest window and the training horizon.

The optional `benchmarks/test_distributed_lags_reference.py` compares
complete training rows with MLForecast 1.1.0 on two local Dask workers.
It covers ordinary daily data, lags, rolling, seasonal, expanding and
exponentially weighted means. Delayed releases, weights and checkpoint
updates are checked separately against the local Falak implementation.
