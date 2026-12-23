# Forecast independent series with Ray

Use Ray Core to fit many independent series in parallel. Each task processes
one complete series, including every backtest origin. This works well when
the panel fits on the driver and each series fits on one worker. For data
already partitioned in a Spark DataFrame, see [Spark](spark.md). To share
coefficients across series, use [shared ridge on Ray](ray-pooled.md).

Install the same package, model dependencies and Python version on the
driver and all workers.

```sh
python -m pip install "falak-ml[ray]"
```

## Run on two local CPUs

This example forecasts daily sales and weekly shipments. Each series gets
its own calendar, model selection and interval calibration. The leaderboard
pools scored predictions across series, so the units should be comparable.

```python
import pandas as pd
import ray

from falak_ml import forecast

daily = pd.DataFrame(
    {
        "unique_id": "sales",
        "ds": pd.date_range("2025-03-01", periods=56),
        "y": [16, 19, 23, 20, 22, 31, 28] * 8,
    }
)
weekly = pd.DataFrame(
    {
        "unique_id": "shipments",
        "ds": pd.date_range("2025-01-05", periods=32, freq="W-SUN"),
        "y": [21, 23, 25, 19] * 8,
    }
)
panel = pd.concat([daily, weekly], ignore_index=True)
models = {
    "last": forecast.seasonal(1),
    "ridge": forecast.regression(strategy="stacked"),
}

ray.init(address="local", num_cpus=2, include_dashboard=False)
try:
    result = forecast.ray_run(
        panel,
        models,
        horizon=2,
        windows=8,
        level=0.8,
        freq="D",
        frequencies={"shipments": "W-SUN"},
        max_pending=4,
    )
    print(result.leaderboard)
    print(result.future)
finally:
    ray.shutdown()
```

For a running cluster, connect with `ray.init(address="auto")`. Falak uses
the active runtime and leaves shutdown to the caller. Model functions must
be serializable and fit afresh at every origin. A regression model in this
example trains separately on each series. For training a shared model across
series, see [global regression](global.md).

## Choose the output

| Function | Returns |
| --- | --- |
| `ray_predict` | Future point forecasts for the requested horizon |
| `ray_backtest` | Historical predictions and observed outcomes over `windows` origins |
| `ray_run` | A `Run` with backtest rows, pooled leaderboard and future forecasts |

Pass the same options as [the corresponding local functions](forecasting.md).
Counts such as `horizon`, `step` and `max_history` use each series' periods.
Workers apply the same release rules. An unpublished target creates a
forecast bridge and future features in `known` need a `known_at` timestamp
strictly before the origin.

The driver reads the input, projects the required columns, and sends each
series to a one-CPU task. `max_pending` bounds the number of outstanding
tasks (default 32) using [Ray's wait pattern](https://docs.ray.io/en/latest/core/patterns/limit-pending-tasks.html).
Results are collected on the driver in string ID order regardless of worker
completion order. If a series fails, the exception identifies its calendar
and ID, and Falak requests cancellation of pending tasks for that call.
For threaded and Dask execution see [independent forecasting](independent.md).
