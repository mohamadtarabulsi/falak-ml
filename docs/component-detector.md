# Find which sensor changed

A single alert across all machines can hide where a fault started. Use
`fit_component_detector` to fit one detector for every machine and signal
on the same observation schedule. Each learns its own baseline and holds
out its own calibration windows.

This example injects one pressure spike. A three-day window sees the spike
for three consecutive days, all on machine B.

```python
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2026-01-01", periods=90)
a = pd.DataFrame(
    dict(
        ds=dates,
        available_at=dates + pd.Timedelta(1, "h"),
        unique_id="A",
        temperature=20.0,
        pressure=100.0,
    )
)
data = pd.concat([a, a.assign(unique_id="B")], ignore_index=True)
data.loc[data.unique_id.eq("B") & data.ds.eq(dates[86]), "pressure"] = 300.0
detector = forecast.fit_component_detector(
    data,
    columns=["temperature", "pressure"],
    as_of=dates[80],
    calibration=19,
    alpha=0.05,
    window=3,
)
print(detector.summary())
scores = detector.score(data, as_of=dates[89])
flags = scores[scores.is_anomaly]
print(flags[["ds", "unique_id", "signal", "anomaly_score", "p_value"]])
assert flags.ds.tolist() == list(dates[86:89])
assert flags.signal.eq("pressure").all() and flags.unique_id.eq("B").all()
```

Both cutoffs are exclusive. Use UTC timestamps without timezone information.
Include preceding rows at scoring time to supply context. A missing signal
leaves its affected windows undecided. A late row delays all its signals.
Keep a row with missing values for a scheduled date when no machine reports.
A date missing from the whole table falls outside the observation schedule.

The smallest possible upper-tail p-value with 19 calibration windows is
1/20. The threshold applies separately to each signal. Overlapping windows
share data, so a run of alerts can reflect one incident. For relationships
across machines or signals, use the [joint detector](incidents.md).

To monitor signed forecast errors, supply a backtest and select a model and
horizon in place of `columns`. The [forecast monitor](monitor.md) also
accepts `component_wise=True` for separate calibration by series.
