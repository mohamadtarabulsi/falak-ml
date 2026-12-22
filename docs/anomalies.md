# Detect anomalies in historical forecasts

Use `forecast.anomalies` on the output of `forecast.backtest` or on
`result.backtest` from `forecast.run`. Pick a model by its name in the
backtest. Both methods check each series and target date once, using the
latest forecast origin. They return the forecast columns and a nullable
`is_anomaly` flag. Count missing flags separately from normal observations.

## Check prediction intervals

The default method flags observations outside the prediction interval.
This example uses yesterday’s value to forecast a daily series.

```python
import pandas as pd

from falak_ml import forecast

series = pd.DataFrame(
    {"ds": pd.date_range("2025-01-01", periods=30), "y": [10] * 29 + [25]}
)
past = forecast.backtest(
    series, {"lag": forecast.seasonal(1)}, horizon=3, windows=15, step=1
)
checks = forecast.anomalies(past, model="lag", as_of="2025-01-31")
alerts = checks[checks["is_anomaly"]]
print(alerts[["ds", "actual", "lower", "upper", "direction", "distance"]])
print(checks["is_anomaly"].isna().sum())
```

The 45 overlapping forecasts cover 17 dates. On January 30 the value of
25 was 15 units above the interval [10, 10]. Seven observations fell
inside their intervals. The first nine dates had too little calibration
history to evaluate.

| Direction | `is_anomaly` | `distance` in the units of the series |
| --- | --- | --- |
| `above` | True | Actual minus upper bound |
| `below` | True | Lower bound minus actual |
| `inside` | False | Zero, including either endpoint |
| `inconclusive` | Missing | Missing |

## Score unusual forecast errors with Isolation Forest

Use `method="isolation_forest"` when you have repeated forecasts at the
same horizon. This unsupervised method needs neither labels nor intervals.
Here the series follows a random walk until the final jump.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(0)
series = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=40),
        "y": np.r_[rng.normal(size=39).cumsum(), 50.0],
    }
)
past = forecast.backtest(
    series, {"lag": forecast.seasonal(1)}, horizon=1, windows=24
)
checks = forecast.anomalies(
    past,
    model="lag",
    method="isolation_forest",
    min_history=20,
    contamination=0.05,
)
columns = ["ds", "residual", "n_history", "anomaly_score", "threshold"]
print(checks.loc[checks["is_anomaly"], columns])
```

The February 9 jump is flagged using 23 earlier errors. For each forecast,
the forest learns from signed errors (`residual` is actual minus prediction)
released **strictly before its origin** for the same model, series and
horizon. `n_history` counts those errors. Earlier forecasts for overlapping
dates contribute only at their own horizon.

- `min_history` defaults to 20. Until there are enough errors and at least
  two distinct values, the score, threshold and flag stay missing.
- Higher `anomaly_score` means the error was easier to isolate. A score
  strictly above `threshold` triggers an alert. The score is unitless and
  does not estimate a probability. Errors beyond the observed range may
  receive the same score as the most extreme training error on that side.
- `contamination` defaults to 0.05. It sets the training score quantile
  used as the cutoff, without guaranteeing a future alert rate. A fixed
  seed makes fitting repeatable. A new forest is fitted at every eligible
  origin, which can be slow on long backtests.

## Which observations count?

- With `as_of`, only observations whose `available_at` is strictly earlier
  are returned. Use UTC timestamps without a timezone. A date means
  midnight, so `as_of="2025-01-30"` excludes the January 30 jump. Omit
  `as_of` to check all historical observations.
- With the default method, a missing interval stays inconclusive even if
  an older forecast had bounds. Without bounds, all interval checks are
  inconclusive.
  Conflicting actuals or release times and malformed bounds raise errors.
- Use intervals calibrated from errors available before each forecast.
  The interval check cannot verify how external bounds were computed.
  An alert warrants investigation. Unusual outcomes can occur even when
  the model and data are sound.
