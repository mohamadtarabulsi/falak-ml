# Forecast a block of dates after a planning gap

A shop needs a two-day order two days in advance. At the time it places
the order, yesterday's sales are still pending. Prices are set five days
in advance and inventory is recorded daily.

Give the model a [lag plan](portable-lags.md) and call its own
`predict` or `backtest` method. The output includes just the dates needed
for the order. Both methods fit a separate pooled regression per requested
lead using the same set of historical decisions.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=84)
rng = np.random.default_rng(24)
prices = rng.uniform(6, 12, size=len(dates))
drivers = pd.DataFrame(
    {
        "ds": dates,
        "stock": rng.integers(60, 100, size=len(dates)),
        "price": prices,
        "price_known_at": dates.shift(-5),
    }
)
orders = pd.DataFrame(
    {
        "ds": dates,
        "y": 70 - 3 * prices + rng.normal(size=len(dates)),
        "available_at": dates.shift(1),
    }
)
model = forecast.covariate_regression(
    drivers,
    estimator=LinearRegression(),
    **forecast.lag_options(
        [-1, -7],
        past=["stock"],
        future=["price"],
        lags_past_covariates=3,
        lags_future_covariates=(1, 2),
    ),
)
block = dict(horizon=2, output_chunk_shift=2)
live = model.predict(orders.iloc[:80], **block)
scored = model.backtest(orders, windows=5, **block)

assert live.origin.eq(dates[80]).all()
assert live.horizon.to_list() == [3, 4]
assert live.ds.to_list() == list(dates[82:])
assert live.bridge.eq(1).all()
np.testing.assert_allclose(scored.prediction.tail(2), live.prediction)
print(scored[["origin", "ds", "horizon", "prediction", "actual"]])
```

## Which dates can each model see?

| Input | Example calendar index | Rule |
| --- | --- | --- |
| Decision | 80 | No inputs published at or after this time |
| Last sales, last inventory | 78 | Both lag one from the first unknown target date, 79 |
| First output | 82 | Skip two dates from the decision at 80 |
| Prices | 81, 82, 83 | Offsets −1, 0 and +1 from the first output |
| Second output | 83 | Same features as the first output, different labels |

The forecast origin is the first date after the supplied target rows.
For backtests, the last window ends on the last observed date. Earlier
origins step back by `horizon` unless you set `step`. Historical examples
replay each window's target delay. When an input arrived late at a
historical decision, the model drops that example for the whole block.
Every series needs at least one complete, eligible training example.
A missing driver row or late release at prediction time raises an error.
Keep a separate release timestamp for each driver with its own schedule.

The shared design follows the offset convention of
[Darts regression models](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.sklearn_model.html).
The test suite checks two shifted linear forecasts against Darts 0.48.1
with no reporting delay. The publication checks also handle the delayed
sales in this example. Use [the generic runner](covariate-lags.md) when
you want to compare models with independent training rows per lead and
future offsets relative to the first unknown target date.
