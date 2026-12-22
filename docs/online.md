# Update a forecast as new observations arrive

Use `fit_online` to maintain one autoregression per series. After the initial
fit, send only the next batch. The model updates in place and can forecast
several horizons without learning from its own predictions.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import fit_online

dates = pd.date_range("2025-01-01", periods=32)
sales = pd.DataFrame(
    {
        "unique_id": np.repeat(["north", "south"], 32),
        "ds": dates.append(dates),
        "y": np.repeat([80, 120], 32) + np.tile(dates.day_of_week, 2),
    }
)
first = sales.ds < "2025-01-31"
model = fit_online(sales[first], lags=(1, 7, 14), forgetting=0.97)
print(model.predict(3)[["unique_id", "ds", "prediction"]])

model.update(sales[~first])
assert model.origin == pd.Timestamp("2025-02-02")
print(model.predict(7)[["unique_id", "ds", "prediction"]])
```

Both `fit_online` and `update` accept a DataFrame or UTF-8 CSV. A single
series only needs `ds` and `y`. Use `freq="W-MON"` for Monday observations
or `freq="MS"` for month starts. The default is daily. Each update must
start at `model.origin`, contain every series and follow the same calendar.
Fit a fresh model to incorporate historical corrections or changed IDs.

## Respect reporting delays

A sales figure dated January 29 and released at midnight on January 31
cannot inform the forecast issued at that same instant. Specify
`available_at` in every batch to simulate delayed releases.

```python
delayed = sales.assign(available_at=sales.ds + pd.Timedelta(2, "D"))
model = fit_online(delayed[first])
result = model.predict(3)
assert result.train_end.eq(pd.Timestamp("2025-01-28")).all()
assert result.bridge.eq(2).all()
assert result.ds.min() == pd.Timestamp("2025-01-31")
model.update(delayed[~first])
```

The filter requires `available_at < origin`. Without the column a value
is available just before the next period. The earliest pending label
holds back every series so training always covers the same dates. The
model forecasts through those missing periods before returning the
requested horizon. Calling `predict` never advances the clock.

Each forecast includes `origin`, one-based `horizon`, `train_end`, the last
published target (`reference`), the number of published periods retained
(`n_train`), the number of periods forecast across the gap (`bridge`) and
the model name `online_ridge`.

## Choose the memory of the model

- `lags=(1, 2, 7, 14)` uses yesterday, two days ago and the last two
  matching weekdays on a daily series. Fitting requires at least one
  more published period than the largest lag.
- `forgetting=1.0` gives all training examples equal weight. At `0.97`
  each observation carries 97% of its previous weight per additional
  period of age. Its weight halves in about 23 periods.
- `alpha=1.0` controls a fixed ridge penalty on the slopes. The intercept
  is unpenalized. Revisit the penalty if the units of the target change.

Each update builds lagged examples for newly available periods, adjusts
the weighted mean and compresses the centered design and response with
a QR factorization. With `k` lags, the retained numerical state per series
is proportional to `max(lags) + k²`, plus rows waiting for release.

## Save between batches

A daily job can store the model as a Python object and go on with the next
batch the day after.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from falak_ml import forecast

with TemporaryDirectory() as directory:
    path = Path(directory) / "sales.falak"
    forecast.save_object(model, path)
    restored = forecast.load_object(path, trusted=True)
assert restored.origin == model.origin
pd.testing.assert_frame_equal(restored.predict(7), model.predict(7))
```

In a real job use a path that stays, and save again after every `update`.
Loading runs code from the file, so [only open files you
trust](persistence.md#save-any-model).
