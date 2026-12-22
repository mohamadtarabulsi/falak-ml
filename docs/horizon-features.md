# Use different features at different forecast horizons

A shop knows tomorrow's price and promotion schedule. For a forecast a week
ahead, neither figure is final. With a direct or stacked regression, specify
which target-date columns are available at each lead.

```python
import pandas as pd
from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=90)
history = pd.DataFrame({
    "ds": dates,
    "y": 40 + dates.dayofweek * 2,
    "price": 10 + dates.dayofweek,
    "promotion": (dates.dayofweek == 5).astype(int),
    "known_at": dates.shift(-1),
})
model = forecast.fit_regression(
    history,
    forecast.regression(strategy="direct"),
    horizon=[1, 7],
    known=["price", "promotion"],
    known_by_horizon={7: []},
)
future = model.make_future_dataframe()
tomorrow = future["ds"] == model.origin
future.loc[tomorrow, "price"] = 11
future.loc[tomorrow, "promotion"] = 0
future.loc[tomorrow, "known_at"] = dates[-1]
print(model.predict(future=future))
```

Each key must be a fitted lead, starting at one. Each value is a subset
of `known`. Omitted leads use all declared columns. To use only price a week
ahead, set `known_by_horizon={7: ["price"]}` and supply a price released in
time for that lead. A shared `known_at` timestamp must cover every selected
value on a row and must precede the forecast origin. For data published on
different schedules, use a release time that covers the latest selected
value. History with insufficient advance notice may leave no eligible
training rows for a lead.

During training and prediction, Falak sets excluded inputs to zero, keeping
one feature layout across leads. An empty list disables the target-date
release check for that lead. Target and past input release checks still
apply. Inspect the design with `forecast.preprocess_regression(...).to_frame()`.

History and updates require all declared columns. A supplied future table
must contain every requested ID and date. Leave unused cells blank or omit
columns that are unused throughout the request. If every requested lead has
an empty selection, call `predict()` without a future table. The selection
survives a [saved regression](persistence.md) round trip.
