# Forecast by local time of day

A shop that opens at 8 a.m. in New York has a different opening hour in UTC
after the spring clock change. `forecast.time_features` computes clock fields
in the shop's zone and keeps training rows, releases and predictions on one
regular UTC grid.

```python
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2024-03-01 05:00", periods=9 * 24, freq="h", tz="UTC")
hour = dates.tz_convert("America/New_York").hour
orders = pd.DataFrame({"ds": dates, "y": 5 + 20 * ((hour >= 8) & (hour < 18))})

calendar = forecast.time_features(
    orders,
    freq="h",
    timezone="America/New_York",
    features=("hour", "weekday", "weekend", "utc_offset"),
    horizon=24,
)
result = forecast.run(
    calendar.frame,
    {"ridge": forecast.regression(calendar=False)},
    freq=calendar.freq,
    known=calendar.known,
    horizon=24,
    windows=3,
    ensemble=False,
    select=False,
    level=None,
)
print(result.future[["ds", "prediction"]].head())
```

The first future row is March 10 at 05:00 UTC, midnight in New York.
The next two rows correspond to 1 a.m. and 3 a.m. local time. The clock
skips 2 a.m. During the fall change, two distinct UTC timestamps share
the same local hour. Include `utc_offset` to distinguish them. In this
example `calendar=False` turns off the regressor's own UTC calendar fields.

## Choose fields and encoding

Omit `features` to infer fields from the frequency unit. Daily data gets
weekday, day of month and day of year. Hourly data adds hour. A 15-minute
series also gets minute. Weekly data gets day of month and ISO week.
Monthly, quarterly and annual series get month, quarter and year respectively.
A frequency such as `QS-MAR` aligns the grid to fiscal quarter starts.
The values of `quarter` always refer to calendar quarters.

| Field | Also accepted | Meaning |
| --- | --- | --- |
| `hour`, `minute`, `second` | `hour_of_day`, `minute_of_hour`, `second_of_minute` | Local clock |
| `millisecond`, `microsecond`, `nanosecond` | | Successive groups of three fractional second digits |
| `weekday` | `dayofweek`, `day_of_week`, `dow` | Monday through Sunday |
| `day`, `dayofyear` | `day_of_month`, `doy` | Position in the month or year |
| `week` | `week_of_year`, `iso_week` | ISO week beginning on Monday |
| `month`, `quarter` | `month_of_year`, `quarter_of_year` | Calendar month or quarter |
| `weekend` | `is_weekend` | 1 on Saturday or Sunday, otherwise 0 |
| `month_start`, `quarter_start`, `year_start` | `is_month_start`, ... | 1 on the first calendar day of the period, otherwise 0 |
| `month_end`, `quarter_end`, `year_end` | `is_month_end`, ... | 1 on the last calendar day of the period, otherwise 0 |
| `days_in_month` | `daysinmonth` | 28 to 31 |
| `year`, `utc_offset` | | Calendar year and minutes east of UTC |

- **Cyclic** is the default. Each periodic field produces a sine and cosine
  pair, such as `time_hour_sin` and `time_hour_cos`. December and January
  are adjacent. The periods for day, day of year and ISO week use the actual
  calendar lengths, including leap years and 53-week ISO years.
- **Continuous** uses one column per field. Set `encoding="continuous"`
  for the zero-based position divided by the maximum position, minus 0.5.
  Monday is −0.5, Sunday is +0.5 and every January 1 starts at −0.5 for
  `time_dayofyear`. The fixed maximum for this field is 365, including
  in shorter years. Scaling requires no fitted statistics.
- **[One-hot](time-onehot.md)** uses a column for each possible position.
  Set `encoding="one_hot"` for fixed columns such as `time_weekday_0` for
  Monday, even when no Monday appears in the training period.

The fields from `weekend` to the end of the table have no cycle. They keep one
column and their natural units in all modes. For your own function of the
date, add a column and pass it in `known`, as in
[this example](polars-dates.md#use-your-own-function-of-the-date).

## Keep publication times intact

Use timezone-aware input or supply UTC timestamps. Naive timestamps are
interpreted as UTC. The `timezone` argument controls feature values only.
An hourly horizon of 24 always covers 24 elapsed hours, even on a local
day with 23 or 25 hours. Pin the time zone database for reproducible
historical rules.

`horizon` sets the minimum number of future periods after the last label.
Already supplied future rows count toward it. Omitting it keeps the input
grid. Generated future rows have empty `y` and `available_at`. Recorded label
releases remain unchanged. For calendar fields alone, `known_at` is the first
timestamp in the panel, earlier than every usable forecast origin.

Pass existing covariates explicitly, such as `known=("discount",)`. The
returned `calendar.known` includes those columns and the new fields.
Supply discount values and `known_at` for every history and future row.
The helper preserves those timestamps, so a discount announced at or after
the forecast origin still fails the availability check. Other unselected
columns are omitted. If several features share one `known_at`, use their
latest publication time. The helper never fills missing discounts.

The field selection and continuous scaling adapt
[AutoGluon's calendar features](https://github.com/autogluon/autogluon/blob/41b497e335aa86d649402a378b2777b97bac5e25/timeseries/src/autogluon/timeseries/utils/datetime/time_features.py),
which build on GluonTS. Falak uses zero-based quarters before scaling, giving
the first and last quarters the same −0.5 and +0.5 endpoints as months.
