# Forecast on business days and calendar boundaries in Polars

Set `freq` on [Polars training and evaluation](polars-run.md) to define one
step. The example forecasts the next three weekdays from Friday's close.
A one-step lag on Monday reads Friday's value.

```python
from datetime import date

import polars as pl
from falak_ml import forecast

days = pl.date_range(date(2024, 1, 1), date(2024, 3, 1), eager=True)
dates = days.filter(days.dt.weekday() <= 5)
rows = pl.DataFrame({"ds": dates, "y": [100 + i % 5 for i in range(len(dates))]})

model = forecast.fit_polars(rows.lazy(), freq="B", horizon=3, lags=[1, 5])
future = model.predict()
assert future["ds"].dt.date().to_list() == [
    date(2024, 3, 4),
    date(2024, 3, 5),
    date(2024, 3, 6),
]
print(future.select("ds", "prediction"))
```

| Frequency | Required dates |
| --- | --- |
| `B` | Monday through Friday, including public holidays |
| `W`, `W-SUN` | Sundays |
| `W-MON` through `W-SAT` | The named weekday |
| `MS`, `ME` | First or last calendar day of each month |
| `QS`, `QE` | First or last day of each calendar quarter, starting in January |
| `YS`, `YE` | January 1 or December 31 |

A positive integer prefix sets the step size. For example, `2ME` starting
on December 31, 2023 continues on February 29 and April 30, 2024. Use
`7D` for equal seven-day steps starting on any weekday.

The first timestamp anchors the sequence. Keep the same time of day in
UTC. Each series needs a contiguous history on that grid. Transfer and
update rows must preserve the fitted phase, including the odd or even
months in a two-month schedule. Calendar validation also runs when a
saved model or [calibrated forecast](polars-calibration.md) is loaded.

Publication timestamps can fall between grid points. A value becomes
usable only at the first origin strictly after its release. For example,
a Friday value published on Saturday is available for Monday's forecast.
Publication exactly at Monday's origin makes the value unavailable for
that forecast. Set the lag to two if Monday must use Thursday instead.

For exchange holidays or locally observed clock changes, construct your
own schedule and pass integer ticks with `freq=1`. Map release times to
the last tick at or before publication to preserve strict cutoffs.
