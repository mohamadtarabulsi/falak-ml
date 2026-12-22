# Catch unusually low or high readings across series

Two meters report at different times. A sharp drop at both meters should
trigger one incident as soon as the second reading arrives. Fit a regression
on each rolling window, learn normal forecast errors from the first ten
windows and monitor the last two with the same limits.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=50)
values = 20.0 + np.sin(np.arange(len(dates)))
values[-1] -= 100
inputs = pd.concat(
    [
        pd.DataFrame(
            {
                "ds": dates,
                "y": values + hour,
                "available_at": dates + pd.Timedelta(hours=hour),
                "unique_id": name,
            }
        )
        for hour, name in [(1, "west"), (4, "east")]
    ]
)
result = forecast.run(
    inputs,
    {"ridge": forecast.regression(lags=(1, 2, 7))},
    horizon=1,
    windows=12,
    select=False,
    ensemble=False,
    level=None,
)
fitted = forecast.fit_signal_limits(
    result.backtest,
    model="ridge",
    as_of=dates[-2],
    method="iqr",
    min_history=10,
)
checks = fitted.detect(result.backtest)
last = checks[checks["ds"] == dates[-1]]
assert len(last) == 2 and last["direction"].eq("below").all()
print(fitted.limits)
```

Each error is the actual value minus the prediction at the selected horizon.
Training uses observations released strictly before `as_of`. Detection
keeps forecasts issued at or after the fitting cutoff. Use naive UTC
timestamps for dates, forecast origins and publication times.

## Decide when to raise an incident

The west reading arrives at 01:00 UTC. The east reading arrives at 04:00.
An exclusive cutoff at 04:00 leaves the second vote pending.

```python
cutoff = dates[-1] + pd.Timedelta(hours=4)
early = fitted.events(result.backtest, vote="all", as_of=cutoff)
assert pd.isna(early["is_anomaly"].iat[-1])

events = forecast.aggregate_alerts(checks, series=fitted.series, vote="all")
assert events["is_anomaly"].iat[-1]
assert events["available_at"].iat[-1] == cutoff
```

`events()` runs detection and aggregation together.
`aggregate_alerts()` also accepts your own boolean `is_anomaly` flags by
`unique_id`, `ds` and `available_at`. Pass the expected series explicitly so
a missing meter cannot lower the threshold. Forecasts for the same target
date must share an origin and horizon.

Use `"any"`, `"all"`, `"majority"` (strictly more than half) or an integer
number of votes. The event time is the earliest release when the threshold
is reached or becomes impossible. A missing, absent or unreleased reading
leaves the event unresolved if it could still change the outcome.

## Score decisions when labels arrive

An operator confirms the second day's incident at 07:00. The first day
still has no label. It contributes to the unlabeled count.

```python
truth = pd.DataFrame(
    {
        "ds": dates[-1:],
        "is_anomaly": [True],
        "available_at": dates[-1:] + pd.Timedelta(hours=7),
    }
)
scores = forecast.score_alerts(
    events, truth, as_of=dates[-1] + pd.Timedelta(days=1)
)
assert scores["tp"].iat[0] == 1 and scores["n_unlabeled"].iat[0] == 1
```

Omit `unique_id` for incident labels. Include it when scoring individual
series against `checks`. A released label without a released decision
counts as inconclusive. Review coverage alongside precision and recall.

## Set limits for a measured value

Use `column` to monitor a numeric series directly. Specify a common threshold
or map every fitted ID to its own threshold. Here the west meter has a
minimum of zero and the east meter has a minimum of five.

```python
meters = forecast.fit_signal_limits(
    inputs,
    column="y",
    as_of=dates[-2],
    method="fixed",
    lower={"west": 0, "east": 5},
)
assert meters.events(inputs, vote="all")["is_anomaly"].iat[-1]
```

| Method | Lower and upper settings |
| --- | --- |
| `fixed` | Minimum and maximum in the signal's units. Supply at least one. |
| `quantile` | Quantile levels between 0 and 1. Defaults to 0.01 and 0.99. |
| `iqr` | Multipliers of the interquartile range below the first quartile and above the third. Both default to 1.5. |

Supplying just one bound disables the other. A mapping can use `None` to
disable one side for a particular series. Values exactly on a limit are
inside. Learned limits require `min_history` nonmissing scores per series
(20 by default). Fixed limits need one released row to identify each
series. The roster stays fixed after training.

For changing baselines see [rolling detection](detection.md). For weights
learned from labeled incidents see [incident aggregation](incidents.md).
