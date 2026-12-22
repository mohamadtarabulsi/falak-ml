# Calendar features for Polars forecasts

Give the estimator information about the day it is predicting. A restaurant
might have a different sales pattern on Fridays, even when predicting three
days ahead. The calendar comes from each target timestamp, so you can forecast
through a change of month without supplying future dates as covariates.

```python
from datetime import datetime

import polars as pl

from falak_ml import forecast

days = pl.datetime_range(
    datetime(2024, 1, 1), datetime(2024, 2, 28), interval="1d", eager=True
)
data = pl.DataFrame(
    {"ds": days, "y": [100 + 30 * (d.weekday() == 4) for d in days]}
)
options = dict(
    horizon=(1, 3),
    date_features=("weekday", "month"),
    date_encoding="one_hot",
    date_timezone="UTC",
)
prepared = forecast.preprocess_polars(data.lazy(), **options)
assert prepared.to_frame()["time_month_2"].sum() == 0  # March is unseen.
model = prepared.fit()
print(model.predict())  # February 29 and March 2
print(forecast.polars_cv(data, windows=2, **options))
```

The same options work with `fit_polars` and `polars_run`. The fitted model
remembers the calendar across updates, transfers, saving and loading.
Recursive predictions calculate each intervening day's features too.

## Choose an encoding

- `raw` uses calendar values, including month 1 for January, weekday 0 for
  Monday and ISO weeks starting at 1.
- `one_hot` assigns one column to every possible value, starting at index 0
  even for months. March is `time_month_2`. An unseen date has a valid column
  but offers no training examples for learning its effect. Day of year takes
  366 columns. For finer units, consider a smaller encoding.
- `cyclic` uses sine and cosine. The period for day of month, day of year and
  ISO week depends on the target month, calendar year and ISO year.
- `continuous` scales values to the range from −0.5 to 0.5 using the full
  domain of each feature.

Periodic fields are `quarter`, `month`, `week`, `day`, `dayofyear`, `weekday`,
`hour`, `minute`, `second`, `millisecond`, `microsecond` and `nanosecond`.
Each subsecond field describes three digits. The fields `year`, `weekend` and
`utc_offset` (minutes) always remain scalar.

Use `date_timezone="America/New_York"`, for example, to derive local calendar
values from UTC timestamps. This leaves the forecast grid and publication
cutoffs in UTC. Include `utc_offset` to distinguish repeated local hours at
the end of daylight saving time. Integer time axes do not have a calendar.
