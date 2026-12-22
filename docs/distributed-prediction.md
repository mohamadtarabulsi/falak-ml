# Forecast a mixed batch of series on Dask

Use `predict_distributed_frame` when a saved model must score existing and new
series together. Each series may start and end on a different date. Its
forecast origin is the first date after its final observation at the fitted
frequency. A newer observation for one series never advances another
series' release cutoff.

## Forecast two stores with different reporting dates

Run `python -m pip install "falak-ml[pooled]"` and run this script. Both
original stores have 35 days of training data. The prediction batch includes
an updated store and a new one. The new store has two more days of
observations, so its forecast starts two days later.

```python
import dask.dataframe as dd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor
import numpy as np
import pandas as pd

from falak_ml.forecast import (
    distributed_model,
    fit_distributed_frame,
    predict_distributed_frame,
)


def store(name, days, area):
    dates = pd.date_range("2025-01-01", periods=days)
    day = np.arange(days)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": dates,
            "y": area * (3 + np.sin(day / 3) + day / 30),
            "area": area,
            "available_at": dates,
        }
    )


def batch(*tables):
    frame = pd.concat(tables, ignore_index=True)
    return dd.from_pandas(frame, npartitions=3)


def main():
    training = batch(store("east", 35, 80), store("west", 35, 120))
    history = batch(store("east", 38, 80), store("north", 40, 100))
    with Client(n_workers=2, threads_per_worker=1) as client:
        estimator = DaskLGBMRegressor(
            n_estimators=4, num_leaves=4, min_child_samples=3, verbosity=-1
        )
        model = distributed_model(client, estimator=estimator, scale=True)
        fitted = fit_distributed_frame(training, model, static=["area"])
        output = predict_distributed_frame(history, fitted, horizon=3)
        result = client.compute(output).result()
        assert len(result) == 6
        assert result["origin"].nunique() == 2
        print(result[["unique_id", "ds", "origin", "prediction"]])


if __name__ == "__main__":
    main()
```

For larger jobs use `dd.read_parquet` for input and
`output.to_parquet("forecasts", write_index=False)` for output with the
client active. History and prediction rows stay on the cluster during
forecasting. The driver holds the fitted model and series IDs. Workers
shuffle complete series together and each assigned group must fit in
worker memory. Validation can fail when the output is computed or written.

## Input checks and state

- Supply contiguous observations for each requested ID with the original
  lag inputs and enough initial values for any differencing. Expanding
  statistics start at the first supplied row.
- For an existing ID, Falak replaces the lag history and checks the original
  static attributes. It preserves the fitted target scales. For a new ID,
  it initializes the scales using that series' released history. IDs removed
  by `subset` cannot reenter as new series.
- Each origin must be on or after the saved model's origin. Every supplied
  label must have arrived strictly before its own origin. A timestamp
  exactly at the origin is too late.
- For known features, pass `future=` with a Dask DataFrame containing
  exactly the requested IDs. Supply each ID's complete grid through the
  final requested lead, even for sparse predictions. Set `known_at` to a
  release strictly before that ID's origin.
- Prediction hooks run on workers in separate batches by partition,
  origin and whether the series is new. Prefer row-wise hooks for results
  independent of batch size.

This operation leaves the original model unchanged. To keep incremental
state for a common origin, use `update_dask` for current IDs or
`transfer_dask` for an entirely new set. To use a
[saved model](distributed-fit.md), load it with `client=client`.
