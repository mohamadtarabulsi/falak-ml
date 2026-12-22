# Forecast series on different calendars

Use `run_independent` when each series has its own history. A store that
reports daily and one that reports weekly can share an evaluation without
padding either calendar. For a model trained jointly on synchronized series,
use [`run`](forecasting.md).

```python
import pandas as pd

from falak_ml import forecast

daily = pd.DataFrame(
    {
        "unique_id": "shop",
        "ds": pd.date_range("2025-09-01", periods=60),
        "y": [30, 36, 40, 32, 35, 43, 46, 42, 41, 37] * 6,
    }
)
weekly = pd.DataFrame(
    {
        "unique_id": "warehouse",
        "ds": pd.date_range("2025-01-05", periods=40, freq="W-SUN"),
        "y": [290, 320, 275, 310] * 10,
    }
)
result = forecast.run_independent(
    pd.concat([daily, weekly]),
    models={"last": forecast.seasonal(1), "four": forecast.seasonal(4)},
    freq="D",
    frequencies={"warehouse": "W-SUN"},
    horizon=2,
    windows=12,
    step=1,
    level=0.8,
)
print(result.future.query("model == 'auto'")[
    ["unique_id", "ds", "prediction", "selected_model"]
])
print(forecast.scores(result.backtest, by=("unique_id", "horizon")))
```

A CSV path works in place of the DataFrame. Each ID needs one row per period
within its own calendar. Use string keys for frequency overrides, including
`"42"` for an integer ID of 42. Unlisted IDs use `freq`, daily by default.
The example forecasts two days for the shop and two weeks for the warehouse.
The seasonal period of four also counts observations on each calendar.

Each fit sees one series and only the history released before that origin.
Model selection and interval calibration stay local to the series and lead.
Custom forecasters must fit afresh on every call. For features supplied with
`known`, append rows with blank `y` through each series' forecast horizon
and provide `known_at` strictly before the origin that uses each row.

The leaderboard pools individual forecast errors across all series. Large
volumes can dominate MAE or RMSE. Inspect the per-series scores above for a
comparison within each calendar. A high score on one calendar cannot change
which model the other series uses.

## Run several series at once

Pass `workers=4` to schedule up to four series concurrently on local threads.
The default of one runs sequentially. Origins within each series always run
in order. Backtest and future rows stay sorted by series ID regardless of
completion order.

Use more than one worker only when your model callables are thread-safe.
Create a fresh estimator inside each call and use a fixed local seed for
randomized fits. If a model already uses multiple threads, limit its own
thread count before adding workers. Benchmark on your data because Python
code that holds the interpreter lock may see little benefit.

## Train across processes or machines

Install the distributed extra on the client and every worker. Keep Python,
Falak ML, Dask and your model libraries at matching versions.

```sh
python -m pip install "falak-ml[distributed]"
```

Save the sample data from the first example.

```python
pd.concat([daily, weekly]).to_csv("sales.csv", index=False)
```

This script uses two worker processes on one machine to fit the daily and
weekly series above. Set `DASK_SCHEDULER_ADDRESS` to the address of a
trusted, configured Dask scheduler to use workers across machines instead.
The CSV path is local to the client.

```python
import os

from distributed import Client

from falak_ml import forecast


def main():
    address = os.getenv("DASK_SCHEDULER_ADDRESS")
    options = {} if address else {"n_workers": 2, "threads_per_worker": 1}
    with Client(address, **options) as client:
        result = forecast.run_independent(
            "sales.csv",
            frequencies={"warehouse": "W-SUN"},
            models={
                "last": forecast.seasonal(1),
                "ridge": forecast.regression(),
            },
            horizon=2,
            windows=12,
            step=1,
            client=client,
        )
        print(result.leaderboard)


if __name__ == "__main__":
    main()
```

For an existing cluster, pass its running synchronous `Client` and leave
`workers=1`. Dask controls parallelism. Custom forecasters must be serializable
and available to workers. Use one thread per worker for libraries that keep
process-wide state.

The client splits the input by ID and sends each series once. One task runs
all training, evaluation and final forecasts for that ID. Each worker needs
room for a whole series and its fitted model. The client needs room for the
input and combined outputs. More workers help when there are many series
to fit. A single large series still fits on one worker.

If a fit fails, the call raises with the series ID and frequency, requests
cancellation of the other tasks in that run and leaves the client open.
Running model code may finish before a cancellation takes effect.
