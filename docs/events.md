# Forecast demand around events

A holiday closure and the rush on the previous day can have different effects.
Generate separate indicators for the days before, during, and after an event,
then pass them to a model as known future inputs.

## Use your own schedule

Run `python -m pip install "falak-ml[forecast]"` to run this example. The
schedule is common to both the training and forecast dates. The targets stop
on July 30, while the next promotion is on July 31.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from falak_ml import forecast

days = pd.date_range("2025-06-01", periods=60)
sales = pd.date_range("2025-06-01", periods=64)[::5]
noise = np.random.default_rng(0).normal(0, 2, size=60)
orders = pd.DataFrame({"ds": days, "y": 10 + 30 * days.isin(sales) + noise})

inputs = forecast.event_features(
    orders,
    {"promotion": sales},
    known_at="2025-05-01",
    offsets=(-1, 0, 1),
    horizon=4,
)
model = forecast.regression(
    LinearRegression(), lags=(1,), windows=(), ewm=(), calendar=False
)
result = forecast.run(
    inputs.frame,
    {"linear": model},
    known=inputs.known,
    freq=inputs.freq,
    horizon=4,
    windows=3,
    select=False,
    ensemble=False,
    level=None,
)
print(result.future.prediction.round(1).tolist())
# [39.1, 10.3, 10.3, 10.3]
```

The generated columns are `promotion_before_1d`, `promotion`, and
`promotion_after_1d`. Use separate keys for independent events. Multiple
events under the same key on one day produce a single 1. All series in the
panel share the same schedule. For different schedules by store, generate
each store's features before combining rows.

## Add public holidays

Run `python -m pip install "falak-ml[holidays]"` for
[public calendars and supported subdivisions](https://holidays.readthedocs.io/).
Pass `observed=False` to exclude substitute dates where the calendar supports
this distinction.

```python
import pandas as pd

from falak_ml import forecast

orders = pd.DataFrame({
    "ds": pd.date_range("2021-07-03", periods=2),
    "y": [23, 4],
})
days = forecast.holiday_features(
    orders,
    "US",
    subdivision="CA",
    known_at="2021-01-01",
    horizon=2,
)
print(days.frame[["ds", "holiday"]])
#           ds  holiday
# 0 2021-07-03      0.0
# 1 2021-07-04      1.0
# 2 2021-07-05      1.0
# 3 2021-07-06      0.0
```

The indicator uses the local calendar day containing the row's timestamp.
For hourly UTC data set `freq="h"` and, for example,
`timezone="America/Los_Angeles"`. Offsets count local days even when clocks
change. A weekly timestamp gets the flag for that day alone. To represent a
whole week's exposure, create daily flags first and aggregate them.

## Record the actual release

`known_at` tells Falak when the **complete schedule** was available, including
days with no event. The example dates assume the schedule was fixed in advance.
A public calendar reflects the installed package's rules. For one-off
closures, corrections, or late announcements, use the calendar available at
the historical origin and record its release explicitly.

* Supply one timestamp or a mapping such as
  `known_at={2024: "2023-12-15", 2025: "2024-12-15"}` keyed by **event year**.
  A December 31 reminder for January 1 depends on the next year's schedule,
  even when there is no event. A January 1 flag after December 31 depends
  on the previous year's schedule.
* Dates in `events` are local dates. Naive `ds` and release times use UTC.
  Each row carries the latest required release across offsets and existing
  inputs. A window fails if an input has yet to be published strictly before
  its origin.
* Pass existing numeric feature names via `known` and include values and
  `known_at` through the forecast horizon. Keep target publication times in
  `available_at`. The helpers preserve those times and leave future targets
  empty.
