# Backtest transformed panel regressions

A store's region is fixed, returns arrive with each day's sales, and next
week's price is already on the calendar. Here is a complete example that
keeps those features separate and tests a single fit at three origins.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast


def store(number, region):
    dates = pd.date_range("2025-01-01", periods=60)
    day = np.arange(len(dates))
    price = 4 + (day % 5) / 2
    return pd.DataFrame(
        {
            "unique_id": f"store-{number}",
            "ds": dates,
            "available_at": dates + pd.Timedelta(hours=22),
            "known_at": dates - pd.Timedelta(days=7),
            "area": 100 * number,
            "region": region,
            "returns": (day + number) % 3,
            "price": price,
            "weight": 1 + (day >= 30),
            "y": 20 + 3 * number + day % 7 - 2 * price,
        }
    )


data = pd.concat([store(1, "east"), store(2, "west")])
base = forecast.regression(
    strategy="direct", lags=(1, 7), windows=(), ewm=()
)
model = forecast.transform(base, differences=(1,), scale=True)
result = forecast.regression_backtest(
    data,
    {"sales": model},
    horizon=2,
    windows=3,
    step=2,
    refit=False,
    known=["price"],
    static=["area"],
    categorical=["region"],
    past=["returns"],
    sample_weight="weight",
    keep_last_n=14,
    after_predict=lambda values: values.clip(lower=0),
)
assert len(result.predictions) == 12
assert result.fitted["fold_origin"].nunique() == 1
print(result.predictions[["unique_id", "origin", "ds", "prediction"]])
```

The example scores two stores at three origins, two days each. The first
origin fits the scaler and the models for both leads. Later origins keep
those parameters and advance the lags and difference anchors with
observations released strictly before the forecast. Switch to `refit=2`
to train again at the third origin or `refit=True` to retrain each time.
Use `predictions` to measure accuracy. The `fitted` table only describes
training examples from actual fits.

## Match inputs to release times

- Each ID must keep the same numeric `static` values and `categorical`
  labels across windows. The first fit determines the category levels.
- A `past` feature must be available when its target is released. For
  multiple steps, use direct or stacked models. Use a separate column
  for target weights, which affect fitting only.
- A planned input in `known` needs a `known_at` timestamp strictly before
  the forecast origin. To use price only for the first scored day, set
  `known_by_horizon={2: []}` in this example. See the
  [lead selection rules](regression-cv.md#weight-the-training-targets-and-limit-future-inputs).
- Delayed sales can require extra forecast steps before the first scored
  date. Refit if that count changes while using per-lead inputs or a
  [shifted forecast](shifted-regression.md). Differenced targets require
  consecutive forecasts beginning immediately after the released history.
- `max_history` limits the observations used for training and must include
  every new release between updates. `keep_last_n` limits stored lag
  history and fitted diagnostic dates per ID once the model has trained.
  Set it high enough for the requested lags and windows.

A `before_predict` callback receives model inputs. An `after_predict`
callback adjusts forecasts in sales units after inverse transformation.
In recursive forecasts the changes feed into later steps. Both callbacks
also run on unscored steps used to bridge a publication delay. See
[transformed regressions](transformed-regression.md) for update details.
