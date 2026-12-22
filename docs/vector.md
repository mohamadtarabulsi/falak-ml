# Forecast related series jointly

If yesterday's inquiries help predict today's orders, an orders-only model
misses a useful input. `forecast.varima()` fits one equation per series using
lags from **all** series. It forecasts the whole vector together, so later
steps can use predicted inquiries without seeing future orders or inquiries.

## Compare a joint forecast with a weekly baseline

This example generates two series with a one-day lead. Inspect the errors by
series and horizon. The lead helps most on the first day because subsequent
inquiries must themselves be forecast.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

rng = np.random.default_rng(41)
inquiries = rng.normal(100, 10, 180)
orders = 7 + 0.6 * np.r_[100, inquiries[:-1]] + rng.normal(0, 2, 180)
data = pd.DataFrame({
    "ds": pd.date_range("2024-01-01", periods=len(orders)),
    "inquiries": inquiries,
    "orders": orders,
}).melt("ds", var_name="unique_id", value_name="y")

models = {
    "weekly": forecast.seasonal(7),
    "joint": forecast.varima((1, 0, 0), alpha=0.5),
}
result = forecast.run(
    data, models, horizon=3, windows=20, ensemble=False, select=False
)
errors = forecast.scores(result.backtest, by=("unique_id", "horizon"))
print(errors[["model", "unique_id", "horizon", "mae"]])
print(result.future[["unique_id", "ds", "model", "prediction"]])
```

Replace `data` with a long table or CSV path. Supply at least two named
series in `unique_id` with the same regular dates in `ds` and numeric `y`.
Pass the panel to `run`, `backtest` or `predict`. The independent runner splits
the panel into single series, which cannot support a vector model.
For incomplete calendars see [Calendar gaps](calendar-gaps.md).

## Decide what the model can see

Set `available_at` if values arrive late. At each origin the runner trains
only through the last consecutive date when every series has been released
strictly before the origin. A late order count cuts off inquiries too. The
model recursively forecasts any intervening dates, recorded in `bridge`,
before the requested horizon.

Use `known=("promotion",)` to include a scheduled promotion. Supply its
numeric value on every historical row and on future rows through the last
requested date, with blank future `y`. The `known_at` timestamp on each row
must precede every origin that uses that row. Each equation can use the
promotion values for every series on the date being predicted. A realized
measurement that becomes available after the origin belongs in a target
series or must be forecast separately.

## Choose the order

`forecast.varima((p, d, q), alpha=0.0, constant=True, max_iter=300)` returns
a point forecaster. Start with a short lag and compare rolling errors before
adding parameters.

- `p` (0–48) sets the number of vector autoregressive lags.
- `d` (0 or 1) models levels or first differences. When `d=1` the model
  accumulates predicted changes from the last released level. The intercept
  allows drift. Known covariates stay in levels.
- `q` (0–8) sets the number of lagged innovations. Choose at least one
  autoregressive or moving-average lag.
- `alpha` adds a nonnegative ridge penalty to all coefficients except
  intercepts. The fit scales each column using training data only. With
  `constant=True` it centers columns and divides by their standard deviation.
  With `constant=False` it divides by their root mean square.

For `K` series, `C` known columns per series and `T` released dates, each
equation has `T - d - p` training rows. This count must exceed `q + 1`.
For an unpenalized fit it must also exceed
`K * (p + q + C) + int(constant)`. Check the earliest training window.
When the design is wide, reduce the lag count or use positive `alpha`.

## How the estimates work

With `q=0` the fit solves least squares for all outputs, using a thin SVD
for ridge. With `q>0` it initializes from the linear fit and jointly estimates
the coefficients by conditional least squares with L-BFGS-B. Innovations
before the first fitted row and beyond the training period are zero.
The sum of the moving-average matrices' Frobenius norms stays below one.
This sufficient condition for invertibility excludes some invertible models.

The iterative fit can reach a local optimum. It raises an error if the
optimizer fails to converge within its budget. The autoregressive part has
no stationarity constraint, so check long-horizon behavior in backtests.
The runner calibrates intervals from past errors separately by series and
lead. These are marginal intervals, with no simultaneous coverage guarantee.
