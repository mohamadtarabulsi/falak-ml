# Forecast after a planning delay

A warehouse closes orders two days ahead. With observations through
Saturday, Sunday's and Monday's orders are already fixed. Forecast Tuesday
and Wednesday directly, without simulating those two intervening days.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

history = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=60),
    "y": 120 + np.arange(60) % 7,
})
recipe = forecast.regression(strategy="direct", lags=(1, 7))
model = forecast.fit_regression(
    history, recipe, horizon=2, output_chunk_shift=2
)
print(model.predict()[["origin", "ds", "horizon"]])
#       origin         ds  horizon
# 0 2025-03-02 2025-03-04        3
# 1 2025-03-02 2025-03-05        4

trial = forecast.regression_backtest(
    history, {"orders": recipe}, horizon=2, output_chunk_shift=2, windows=5
)
assert trial.predictions["horizon"].tolist() == [3, 4] * 5
print(trial.predictions[["origin", "ds", "actual", "prediction"]])
```

The origin is the first date after the observed history. Lead 1 falls
on that date. A shift of two and a block length of two train leads 3
and 4. The model uses calendar steps at the specified `freq`. Updating
with the next observation moves the block forward one step.

## Serving a shifted model

- Call `predict()` for the entire block. An explicit prediction horizon
  is an upper bound on absolute leads, so `predict(3)` returns only lead 3.
  Requests before or beyond the fitted block raise an error.
- `make_future_dataframe()` lists just the forecast dates. Supply known
  features on these dates with `known_at` strictly before the origin.
  To omit all known inputs on lead 4, set `known_by_horizon={4: []}`
  when fitting. Lead 3 still requires them.
- Both direct and stacked regressions support the shift. Recursive models
  need intermediate predictions and reject it. To choose nonconsecutive
  leads, use `horizon=[3, 7]` without a shift in `fit_regression` or
  `preprocess_regression`.

## Rolling evaluation and late observations

The [regression backtest](regression-cv.md) advances by the block length
unless you set `step`. Use `step=1` to issue a forecast every day.
Keep the full historical calendar in the input. A skipped label cannot
enter the fit that skipped it, but may become available to a later fit.

Suppose two more observations are unpublished at an origin. The model
now trains leads 5 and 6 from the last released observation. The
`fitted` table shows these training leads. The `predictions` table still
reports leads 3 and 4 from the issue date and records the extra delay in
`bridge=2`. Supply `known_by_horizon` using the scored leads, even with
delayed releases. Use the default `refit=True` when delays vary. A frozen
shifted fit rejects changes in delay between fits.
