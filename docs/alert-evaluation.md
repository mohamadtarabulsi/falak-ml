# Evaluate alert windows and notification delays

A sensor fault on Monday can trigger a three-day anomaly detector on
Wednesday. To judge that alert, ask whether **any** date from Monday through
Wednesday had a reviewed fault. To measure the response time, compare the
first published alert to the start of the fault.

This example trains a monitor on one series with a repeating one-step
baseline and scores a new period. A single spike triggers four alerts.
Three windows contain the spike. The fourth contains the return to baseline,
which also surprised the model.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2026-01-01", periods=40)
data = pd.DataFrame({
    "unique_id": "north",
    "ds": dates,
    "y": np.arange(40, dtype=float),
    "available_at": dates + pd.Timedelta(2, "h"),
})
data.loc[33, "y"] += 22
monitor = forecast.fit_anomaly_monitor(
    data, as_of=dates[30], model=forecast.seasonal(1),
    window=3, windows=24, calibration=6, alpha=0.15,
)
cutoff = dates[39]
checks = monitor.score(data, as_of=cutoff)
labels = checks[["unique_id", "ds"]].copy()
labels["is_anomaly"] = labels.ds.eq(dates[33])
labels["available_at"] = labels.ds + pd.Timedelta(8, "h")
report = forecast.evaluate_alerts(
    checks, labels, window=monitor.window, as_of=cutoff,
    score="anomaly_score",
)
print(report.scores[["detector", "n", "tp", "fp", "precision", "recall"]])
print(report.incidents[["start", "n_alerts", "first_alert_at", "delay"]])
assert report.scores.iloc[0].precision == 0.75
assert report.incidents.delay.iloc[0] == pd.Timedelta(2, "h")
assert report.curves.n_scored == 7
```

## Prepare the calendar

Supply one detector stream per `unique_id` and one row per scheduled date,
including abstentions. Use `freq="h"` for hourly checks. Filter to a single
model and lead before evaluating multiple forecasts for the same outcome.
The monitor above makes a joint decision, so the identifier in its output
is `joint`. For individual series, fit with `component_wise=True` and provide
reviews keyed by those series.

Use timezone-naive UTC timestamps. In `checks`, set `available_at` to the
time each decision became available. In `labels`, use the time the reviewer
published the classification. A replay using `as_of` sees only releases
strictly before the cutoff. Omit `as_of` for a final review with no cutoff.

## Interpret the four tables and curves

- `windows` contains a trailing target for each check. The first two dates
  lack three dates of reviews. An omitted review or a pending one also makes
  its windows ungraded. Set `window=1` to evaluate individual dates.
- `scores` shows pooled counts, rates and coverage for the combined decision
  and each `flag_*` column. Missing decisions count as inconclusive on
  reviewed windows.
- `incidents` groups consecutive reviewed fault dates. Pending reviews break
  runs. Each row counts fully reviewed overlapping windows, explicit decisions
  and positive alerts. The first alert is whichever became available earliest.
  No alert yields a missing delay. Check `n_decisions` before interpreting
  an uncovered incident as a miss. One window can cover several incidents,
  so the fraction covered measures exposure to alerts, with no one-to-one
  matching guarantee.
- `curves` includes ROC and precision-recall tables if you pass a score whose
  larger values indicate more unusual windows. The scored windows must contain
  both classes. Omit `score` to evaluate decisions alone.

For a retrospective plot of which dates contributed to the alerts, see
[trace an unusual forecast back to its dates](window-scores.md).
