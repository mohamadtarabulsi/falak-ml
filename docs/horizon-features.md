# Use different features at different forecast horizons

A shop knows tomorrow's price and promotion schedule. For a forecast a week
ahead, neither figure is final. With a direct or stacked regression, specify
which target-date columns are available at each lead. `Predictor` takes the
same option for its regressions and [count models](count-regression.md).

```python
import pandas as pd
from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=90)
history = pd.DataFrame({
    "ds": dates,
    "y": 40 + dates.day_of_week * 2,
    "price": 10 + dates.day_of_week,
    "promotion": (dates.day_of_week == 5).astype(int),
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
time for that lead. A shared `known_at` timestamp must precede the forecast
origin for every selected value on a row. History with insufficient advance
notice may leave no eligible training rows for a lead.

Suppose promotions are fixed a month ahead and the price only two days
ahead. The two columns share one `known_at`, and lead 7 needs the promotion
seven days early. Set `known_at` to the release of the promotion and let
`known_by_horizon` keep the price out of the leads it cannot reach. Falak
then checks the promotion's schedule. That the price is out in time for the
leads that do use it is for you to check.

During training and prediction, Falak sets excluded inputs to zero, keeping
one feature layout across leads. An empty list disables the target-date
release check for that lead. Target and past input release checks still
apply. Inspect the design with `forecast.preprocess_regression(...).to_frame()`.

History and updates require all declared columns. A supplied future table
must contain every requested ID and date. Leave unused cells blank or omit
columns that are unused throughout the request. If every requested lead has
an empty selection, call `predict()` without a future table. The selection
survives a [saved regression](persistence.md) round trip.

## Carry the last published value to later days

A temperature forecast covers the next two days. For the third day the best
guess is still the temperature of the second. Store on each row the newest
value that was public that evening, and declare it as a past input.

```python
import numpy as np

rng = np.random.default_rng(4)
dates = pd.date_range("2025-01-01", periods=202)
temperature = [15.0]
for change in rng.normal(size=len(dates) - 1):
    temperature.append(3 + 0.8 * temperature[-1] + change)
sales = pd.DataFrame({
    "ds": dates,
    "temperature": temperature,
    "known_at": dates.shift(-30),
})
sales["y"] = 5 * sales["temperature"] + rng.normal(size=len(dates))
sales["latest"] = sales["temperature"].shift(-2)
train = sales.iloc[:195]

for past in ([], ["latest"]):
    predictor = forecast.Predictor(
        7,
        known=["temperature"],
        known_by_horizon={lead: [] for lead in range(3, 8)},
        past=past,
    )
    predictor.fit(
        train, {"ridge": forecast.regression(strategy="direct")}, windows=10
    )
    print(past, round(predictor.leaderboard()["mae"].iloc[0], 2))
```

```text
[] 5.75
['latest'] 4.46
```

With several series, shift within each one:
`sales.groupby("unique_id")["temperature"].shift(-2)`. The last two training
rows take their value from the published forecast, so build the column before
you cut off the future rows. The numbers are average errors over ten past
weeks.
