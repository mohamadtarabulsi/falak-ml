# Forecast selected dates after differencing

Use selected leads when the decisions concern only particular dates.
For example, a store might place orders for delivery in two and five
days. A forecast of the fifth daily change alone cannot recover the
level on day five. Falak fits the complete path, inverts the differences,
then returns the requested dates in original units.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

day = np.arange(70)
history = pd.DataFrame({
    "unique_id": "shop",
    "ds": pd.date_range("2025-01-01", periods=len(day)),
    "y": 120 + day + 9 * np.sin(2 * np.pi * day / 7),
})
recipe = forecast.transform(
    forecast.regression(strategy="direct", lags=(1, 7), windows=(7,)),
    differences=1,
)
orders = forecast.fit_regression(
    history, recipe, horizon=[2, 5], fitted=True
)

assert len(orders.make_future_dataframe()) == 5
assert orders.predict(4)["horizon"].tolist() == [2]
assert sorted(orders.fitted_values()["horizon"].unique()) == [2, 5]
print(orders.predict()[["ds", "horizon", "prediction"]])
```

## Working with intermediate forecasts

- Direct and stacked strategies support selected leads. For a consecutive
  block beginning on day three, use `horizon=2, output_chunk_shift=2`
  to return days three and four. Use absolute leads in `predict`.
- With explicit or automatic differences, budget training time and history
  for every lead through the last one. Automatic choices can differ by
  series or change after transfer. The fit includes intermediate leads
  even when no difference is selected on the original data.
- `training_rows` counts the rows used by the underlying estimators.
  Prediction callbacks also see intermediate steps. `fitted_values()`
  and `predict()` expose the requested leads.
- Use `make_future_dataframe()` to build the full input grid. Supply
  future features released **before** the forecast origin at every lead
  that needs them. Use `known_by_horizon={1: [], 3: [], 4: []}` at fit
  time to use known features only for days two and five in this example.
  Omitted mapping keys default to all known features.
- Updates, subsetting, transfer, history replacement and
  [archive reloads](transform-archive.md) keep the selected dates.
  Fits without differencing continue to train only the selected leads.
