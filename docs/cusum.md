# Catch persistent bias in a forecast

Daily errors can stay inside their prediction intervals even after a model
starts to underpredict every day. A cumulative sum (CUSUM) chart adds up
evidence across releases. It can flag the change while each individual
error still looks ordinary.

## Find a change in backtest errors

This series switches to a steady rise on January 23. Use the previous value
as the forecast and learn the usual error from the first 21 releases.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=30)
series = pd.DataFrame(
    {
        "ds": dates,
        "y": 100 + np.cumsum([0] + [-1, 0, 1] * 7 + [1] * 8),
    }
)
past = forecast.backtest(
    series, {"lag": forecast.seasonal(1)}, horizon=1, windows=29
)
monitor = forecast.fit_cusum(
    past, as_of="2025-01-23", model="lag", threshold=3
)
checks = monitor.score(past)
alerts = checks[checks.is_anomaly]
assert alerts.ds.tolist() == [dates[26]]
print(alerts[["change_start", "ds", "direction", "anomaly_score"]])
```

The first alert concerns January 27. Its `direction` is `up` because
`actual - prediction` increased. Each one-unit miss adds about 0.695 to the
upper sum, which reaches 3.476 on the fifth day. The elevated run began on
January 23, reported in `change_start`. This is the first contributing
observation in publication order. The chart cannot establish the cause or
exact time of a change.

## Monitor new reports in batches

```python
middle, first = monitor.update(past, as_of="2025-01-25")
end, last = middle.update(past, as_of="2025-01-31")
pd.testing.assert_frame_equal(
    pd.concat([first, last], ignore_index=True), checks
)
print(end.summary())
```

Each `update` returns a new monitor and decisions for publications in
`[previous as_of, new as_of)`. Use UTC datetimes with no timezone attached.
Late results count when released, including outcomes for earlier target
dates. Ties within a chart follow target date order. `available_at` is the
decision time, and `change_available_at` gives the release time of the
first contributing observation. `score` replays from the current cutoff
without advancing it. Pass `as_of` to restrict that replay to earlier
publications.

Supply full history or a complete batch for each release interval. Keep one
immutable outcome per series and target, with one forecast per horizon.
The monitor keeps just the reference and running sums per chart. It cannot
identify a revision to an earlier target in a separate batch. For corrections
replay the corrected history from the beginning.

## Choose a signal and tune alert sensitivity

To monitor a different signal, provide `column`. A standalone score table
needs `unique_id`, `ds`, `available_at` and that numeric column. It can
also include `origin` and `horizon`. Missing scores yield an inconclusive
decision and leave the chart unchanged.

```python
scores = past[["unique_id", "ds", "available_at"]].assign(
    error_size=(past.actual - past.prediction).abs()
)
errors = forecast.fit_cusum(
    scores, as_of="2025-01-23", column="error_size", direction="up"
)
print(errors.score(scores)[["ds", "cusum_up", "is_anomaly"]])
```

- Fit on a stable period. Each series and lead needs at least `min_history`
  observed values (default 20) released strictly before the cutoff.
  The chart fixes their mean and sample standard deviation. For a constant
  baseline supply a positive `scale` in signal units, common to all charts.
- For standardized value `z`, update the upper sum with
  `max(0, previous + z - allowance)` and the lower sum with
  `max(0, previous - z - allowance)`. The default allowance of 0.5 targets
  a change of about one standard deviation. See the
  [NIST guide to CUSUM charts](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm).
- Track `both` directions or select `up` or `down`. The largest active sum
  is `anomaly_score`. When it reaches `threshold` (default 5), the decision
  records the crossing and both sums reset. A persistent shift can alert
  again. `summary()` shows the running sums after any reset.
- Tune the threshold on an earlier replay with known stable and changing
  periods. Check false alerts and delay on later observations. Serial
  dependence, overlapping forecasts and monitoring many series can change
  the false alert rate. To evaluate against labeled events, select one
  horizon at a time and use [detection scores](detection.md).
