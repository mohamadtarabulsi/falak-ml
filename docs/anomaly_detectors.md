# Monitor forecast errors against a fixed history

Fit once on a reference period and score later batches against the same
baseline. This keeps a sustained shift visible as new data arrives. For
a rolling baseline or a single alert per target date, see
[historical anomaly checks](anomalies.md).

## Flag a jump and measure false alarms

A daily series usually moves by at most two units. The last day has a
known incident. Score a one-day forecast and check the alerts against
independent event labels.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=80)
changes = np.tile([-2, -1, 0, 1, 2], 16)
changes[-1] = 20
data = pd.DataFrame({"ds": dates, "y": 100 + changes.cumsum()})
past = forecast.backtest(
    data, {"lag": forecast.seasonal(1)}, horizon=1, windows=60, level=None
)
detector = forecast.fit_anomaly_detector(
    past, model="lag", as_of=dates[60], method="mad"
)
checks = detector.score(past)
alerts = checks.loc[checks["is_anomaly"]]
print(alerts[["ds", "residual", "anomaly_score", "threshold"]])
checks["actual_anomaly"] = checks["ds"].eq(dates[-1])
report = forecast.anomaly_scores(checks, by=("horizon",))
print(report[["n_scored", "tp", "fp", "fn", "precision", "recall"]])
assert report.loc[0, "tp"] == 1 and report.loc[0, "fp"] == 0
```

The detector fits signed errors (`actual - prediction`) separately for
each series and lead. A training outcome must be released strictly before
the fit cutoff. Scoring retains forecasts issued at or after that cutoff.
Pass `detector.score(past, as_of=timestamp)` to include only outcomes
released strictly before a later timestamp. Both cutoffs use timezone-naive
UTC. Scoring keeps every eligible forecast, so one incident may be
evaluated at several leads. Use `by=("horizon",)` to measure them separately.

## Watch months of hourly data

`forecast.backtest` fits a new model at every date. For a long hourly series
fit once instead with `regression_backtest(refit=False)`. The model then
keeps its weights, sees each hour only after the one before it was public,
and goes through thousands of hours in about a second. The detector learns
the usual errors up to its cutoff and stays fixed from there.

```python
hours = pd.date_range("2025-01-01", periods=24 * 90, freq="h")
rng = np.random.default_rng(3)
daily = np.sin(hours.hour.to_numpy() / 24 * 2 * np.pi)
rides = 200 + 80 * daily + rng.normal(0, 5, len(hours))
rides[2000] += 90
hourly = pd.DataFrame({"ds": hours, "y": rides})
past = forecast.regression_backtest(
    hourly,
    {"lags": forecast.regression(lags=(1, 24, 168))},
    horizon=1,
    windows=1400,
    step=1,
    freq="h",
    level=None,
    refit=False,
    fitted=False,
).predictions
detector = forecast.fit_anomaly_detector(
    past,
    model="lags",
    as_of=hours[1800],
    method="quantile",
    contamination=0.001,
)
checks = detector.score(past)
print(checks.loc[checks["is_anomaly"], ["ds", "actual", "prediction"]])
assert checks.loc[checks["ds"] == hours[2000], "is_anomaly"].all()
```

An event also disturbs the forecasts that use it as a lag, here one hour
and one day later. That can cause extra alerts at those times.

## Choose a detector

The default `contamination=0.05` controls the threshold. A score must
strictly exceed it to trigger an alert. The realized alert rate can differ
from this setting, particularly with ties or distribution shifts.

| Method | Score and threshold |
| --- | --- |
| `mad` | Absolute distance from the historical median divided by the median absolute deviation. The cutoff uses a two-sided normal reference in the same units. |
| `quantile` | Absolute distance from the median in target units. The cutoff is the upper empirical quantile at one minus the contamination fraction, rounded up to an observed value. |
| `isolation_forest` | Negative isolation forest score with a fixed seed and a threshold learned on training errors. Beyond the training range the score saturates. |
| `lof` | Negative Local Outlier Factor score in novelty mode. Uses up to 20 neighbors and a threshold learned from the historical neighborhood scores. |

The default `min_history=20` applies per series and lead. An unseen group
has `n_history=0`. Short histories, zero MAD for `mad`, and constant data
for either learned estimator leave `is_anomaly` missing. The quantile
method can detect departures from a constant baseline.

Use boolean labels for `actual_anomaly`. Missing labels and missing flags
are excluded from the confusion matrix. Compare `n`, `n_labeled` and
`n_scored` to see how many rows were eligible. Precision, recall, false
positive rate and F1 are missing when their denominators are zero.
