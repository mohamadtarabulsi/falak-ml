# Combine anomaly detectors

A large forecasting error can signal a change in demand or a bad measurement.
Combine an operational limit with thresholds that adapt to past errors.
Use incident labels to measure how often each detector and the combined
vote miss an incident or raise a false alarm.

## Flag large forecast errors

This series has a single jump on its final day. Three rules check the
one-day forecast from a seasonal baseline. The absolute limit is ten units.
The other two rules learn their thresholds from previous forecasts.

```python
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.detection import Detector, detect, detection_scores

series = pd.DataFrame(
    {"ds": pd.date_range("2025-01-01", periods=30), "y": [10] * 29 + [25]}
)
past = forecast.backtest(
    series, {"lag": forecast.seasonal(1)}, horizon=1, windows=20
)
rules = {
    "limit": Detector("fixed", 10),
    "tail": Detector("quantile", 0.95, min_history=5, window=10),
    "robust": Detector("mad", 3, min_history=5),
}
checks = detect(past, rules, model="lag", vote="majority", as_of="2025-01-31")
print(checks.loc[checks.is_anomaly, ["ds", "actual", "prediction", "n_votes"]])
assert checks.is_anomaly.sum() == 1
assert checks.is_anomaly.isna().sum() == 5
assert checks.n_votes.iloc[-1] == 3
```

You can pass `result.backtest` from `forecast.run` in place of `past`.
Each row represents the latest forecast for one target date and series.
Inspect `score_tail`, `threshold_tail`, `n_history_tail` and `flag_tail`
to see how the quantile detector voted. A score must strictly exceed
the threshold. A value exactly on the threshold counts as normal.

## Evaluate the decisions

Use a separate incident log keyed by `unique_id` and `ds`. For this example
the jump on January 30 is the only incident. In production, mark a date
`False` only when you know there was no incident. Leave unreviewed dates
out or give them a missing flag.

```python
labels = checks[["unique_id", "ds"]].copy()
labels["is_anomaly"] = labels.ds.eq(pd.Timestamp("2025-01-30"))
report = detection_scores(checks, labels).set_index("detector")
print(report[["n", "n_inconclusive", "coverage", "precision", "recall", "f1"]])
assert report.loc["combined", "coverage"] == 0.75
assert report.loc["combined", "tp"] == 1
assert report.loc["limit", "n"] == 20
```

Scores pool labeled rows with a definite decision. Coverage divides that
count by all labeled rows. A missing flag on a labeled row contributes to
`n_inconclusive`. A missing label contributes to `n_unlabeled`. Undefined
rates are NaN. Compare coverage alongside precision and recall, since a
detector can abstain on difficult cases. This evaluator also accepts
[interval and isolation forest checks](anomalies.md).

## Monitor a score stream

To use other signals, give each detector a numeric column and omit `model`.
Here the first two available sensor readings establish the reference
range. The reading for January 2 arrives just as the January 4 decision
window starts, so it cannot influence that threshold.

```python
dates = pd.date_range("2025-01-01", periods=5)
stream = pd.DataFrame(
    {
        "unique_id": "sensor",
        "ds": dates,
        "available_at": dates,
        "vibration": [1, 40, 2, 8, 2],
    }
)
stream.loc[1, "available_at"] = dates[3]
rules = {"vibration": Detector("iqr", column="vibration", min_history=2)}
readings = detect(stream, rules)
assert readings.n_history_vibration.iloc[3] == 2
assert readings.is_anomaly.iloc[3]
```

For a score stream `origin` defaults to `ds` and `horizon` to one. Use
timezone-naive UTC datetimes. Each row needs a release timestamp
`available_at` at or after `ds`. When several scores share a row, set that
timestamp to the latest release of any input used to compute the row.
Compute each score with information available by its release. The detector
cannot reconstruct what went into an externally computed score.

## Choose a rule and a vote

By default each detector uses absolute forecast error. To watch a single
direction use `score="residual"` for actual minus predicted or
`score="shortfall"` for predicted minus actual. A `column` can supply
scores for a forecast backtest too.

| Method | Default cutoff | Decision threshold |
| --- | --- | --- |
| `fixed` | Required | Absolute upper limit in score units |
| `quantile` | 0.95 | Empirical quantile with linear interpolation |
| `iqr` | 1.5 | Upper quartile plus the cutoff times the interquartile range |
| `mad` | 3 | Median plus the cutoff times 1.4826 times the median absolute deviation |
| `isolation_forest` | 0.05 | Forest anomaly score threshold at the specified contamination rate |

Fitted rules require 20 earlier scores by default. Each fit uses a single
series and horizon. Only observations released strictly before the forecast
origin can enter training. With overlapping forecasts, earlier origins for
the same target may supply history for their own lead once released.
Use `window` to limit each fit to the latest valid scores in release order.
Equal release times are ordered by target date. `as_of` filters reported
outcomes to releases strictly before that timestamp. A flag becomes
observable only when the forecast outcome or input score arrives.

Short histories and missing input scores cause abstentions. A forest also
abstains on constant history and refits at each eligible origin. Use a fixed
limit or quantile for cheaper monitoring. The default strict majority
requires more than half of all detectors. Choose `vote="any"`,
`vote="all"`, or a positive count for another quorum. `n_available` counts
definite decisions and `n_votes` counts positive decisions. If unresolved
votes could change the result, `is_anomaly` stays missing.
