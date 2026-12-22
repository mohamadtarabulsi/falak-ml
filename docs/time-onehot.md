# Forecast with one-hot calendar features

A shop can have a Monday delivery spike and a Saturday sale. Use
`encoding="one_hot"` to let a regression model learn separate effects for
each weekday. Choose a short list of fields to keep the design small.

```python
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2024-01-01", periods=60, freq="D")
orders = pd.DataFrame({
    "ds": dates,
    "y": 20 + 8 * (dates.day_of_week == 0) + 12 * (dates.day_of_week == 5),
})
calendar = forecast.time_features(
    orders,
    features=("weekday", "month"),
    encoding="one_hot",
    horizon=7,
)

# Only January and February have labels. March already has a column.
assert len(calendar.known) == 7 + 12
assert calendar.frame.time_month_2.tolist() == [0] * 60 + [1] * 7

result = forecast.run(
    calendar.frame,
    {"ridge": forecast.regression(calendar=False)},
    freq=calendar.freq,
    known=calendar.known,
    horizon=7,
    windows=2,
    level=None,
    select=False,
    ensemble=False,
)
print(result.future[["ds", "prediction"]])
```

The schema depends only on the fields requested. Each periodic field gets
one column per possible position, even when that position never appears in
training. Exactly one of those columns is 1 per row. Reserving a column for
March keeps the input shape stable. The model still needs March observations
to learn a March effect.

## Read the column names

`time_<field>_<position>` uses zero-based positions, in ascending order
within each requested field. For example, `dow` and `day_of_week` both
produce `time_weekday_0` through `time_weekday_6`.

| Field | Positions | Meaning |
| --- | --- | --- |
| `weekday` | 0–6 | Monday through Sunday |
| `day` | 0–30 | First through 31st of the month |
| `month`, `quarter` | 0–11, 0–3 | January or first calendar quarter starts at 0 |
| `dayofyear` | 0–365 | January 1 is 0. December 31 is 365 in leap years and 364 otherwise |
| `week` | 0–52 | ISO week 1 through 53. January 1 can be in the previous ISO year |
| `hour`, `minute`, `second` | 0–23, 0–59, 0–59 | Local wall clock |
| `millisecond`, `microsecond`, `nanosecond` | 0–999 each | Successive groups of three fractional second digits |

Fields without a cycle, such as `year`, `weekend`, `month_end` and
`utc_offset`, stay scalar. Set `timezone` for local
dates and hours. Include `utc_offset` to distinguish repeated hours when
the clocks turn back. See [local time and publication rules](time-features.md)
for handling existing covariates and release dates.

The returned indicators are dense unsigned bytes. At daily frequency the
default fields expand to 404 columns. Downstream models can convert them
to floating point and use considerably more memory. Select only the
fields you need or use the default cyclic encoding for two columns per
periodic field.
