# Correct observation history without retraining

When a shop corrects yesterday's sales after you issued a forecast, use
`replace_history` to regenerate the next forecast with the same fitted
estimators. The method returns a new forecasting object, leaving the previous
one available for comparison.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

series = pd.DataFrame(
    {
        "unique_id": "shop",
        "ds": pd.date_range("2024-01-01", periods=42),
        "y": np.arange(42, dtype=float) + 100,
    }
)
recipe = forecast.transform(forecast.regression(), differences=(1,))
original = forecast.fit_regression(series, recipe, horizon=2)
original.update(series.tail(1).assign(ds=pd.Timestamp("2024-02-12"), y=125.0))
revision = series.tail(1).assign(ds=pd.Timestamp("2024-02-12"), y=142.0)
corrected = original.replace_history(pd.concat([series, revision]))
print(original.predict())
print(corrected.predict())
```

Pass the complete corrected history for every current ID. The histories
can start at different dates and must end together, without gaps. The first
forecast date must stay the same or advance on the fitted calendar. Include
the original static fields and past inputs. For `fit_regression` include any
selected known inputs and their publication times too. Supply the real
`available_at` timestamps for delayed observations. Every observation must
be released strictly before the new forecast date.

The method rebuilds lags, exponential and expanding statistics, differencing
anchors and reference values. Supplying a shorter history restarts those
statistics from its first row. Regression scales stay fixed. A model trained
with `fit_polars` honors its original `max_history` and `freeze_scale`
settings. Pass its future plan separately to `predict` after replacement.

Use `update` for consecutive new observations and `transfer` for unseen
IDs. Retrain if a correction should also change the learned coefficients.
Replacement discards in-sample diagnostics because they refer to the old
training rows. A revised history can change a forecast at the current origin,
but it cannot establish what was known at an earlier issue date.
