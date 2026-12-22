# Choose lags from the sampling frequency

Use `calendar_lags` to give a regression recent values and observations
around recurring calendar periods. The offsets count observations, so
on a monthly grid lag 12 means the same month last year.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

data = pd.DataFrame({
    "ds": pd.date_range("2018-01-01", periods=72, freq="MS"),
    "y": np.arange(72.0),
})
lags = forecast.calendar_lags("MS", lag_ub=13)
assert lags == (1, 2, 3, 4, 5, 6, 7, 11, 12, 13)
assert forecast.seasonal_period("MS") == 12
model = forecast.regression(lags=lags)
result = forecast.predict(data, {"ridge": model}, horizon=3, freq="MS")
print(result[["ds", "prediction"]])
```

- `lag_ub` caps every offset, including the seven recent lags. Choose a cap
  below the shortest training window and allow enough rows to fit the model.
- `num_lags` limits the count to the smallest offsets. Use
  `num_default_lags=0` to request seasonal neighborhoods on their own.
  This can produce an empty tuple, for example on an annual grid.
- `seasonal_period` returns one reference cycle in observations. It uses a
  day for minute and hour grids, a week for day grids and a year for month
  and quarter grids. It returns 1 for weekly and subminute grids or when
  the cycle is not divisible by the step.

A business day grid assumes five observations per week. A business hour
grid uses a nine-hour reference day. For a custom calendar, set offsets
explicitly. Lag selection uses only the frequency. To detect a cycle from
the values themselves, see [seasonality](seasonality.md).

The implementation adapts the [AutoGluon and GluonTS lag
rules](../THIRD_PARTY_NOTICES.md#autogluon-and-gluonts). Exact division
keeps eight weeks at 40 business days. Dividing by a floating-point
approximation of one fifth before rounding down can select 39 instead.
