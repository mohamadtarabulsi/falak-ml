# Train one model on related series of different lengths

A new shop has 10 days of sales. Another has 30. With a seven-day input
window the two shops contribute 3 and 23 next-day examples. The regression
learns one set of coefficients from all 26 examples. Each shop keeps its
own lags and target scale.

```python
import pandas as pd
from falak_ml import forecast

def shop(name, days):
    return pd.DataFrame({
        "unique_id": name,
        "ds": pd.date_range(end="2025-01-30", periods=days),
        "y": [10 + day % 7 for day in range(days)],
    })

sales = pd.concat([shop("east", 30), shop("west", 10)])
model = forecast.fit_regression(sales, horizon=3)
assert model.training_rows == (26,)
print(model.predict())

observed = model.make_future_dataframe(1).assign(y=[12, 14])
model.update(observed)
print(model.predict())
```

Use one regular frequency and a common final observation date. Different
start dates are fine. The shortest history must cover the largest lag or
window. A series with exactly that much history can receive a forecast
using weights learned from longer series. Interior gaps, duplicate keys,
and missing targets raise an error. Train hourly and weekly data in
separate groups. Use [independent runs](independent.md) when the series
have different calendars or need separate models.

## Add information known at different times

```python
data = sales.assign(
    region=sales["unique_id"].map({"east": "urban", "west": "coastal"}),
    floor_area=sales["unique_id"].map({"east": 120, "west": 90}),
    visitors=sales["y"] * 3,
    holiday=0,
    known_at="2024-01-01",
)
direct = forecast.fit_regression(
    data,
    forecast.regression(strategy="direct"),
    horizon=3,
    static=["floor_area"],
    categorical=["region"],
    past=["visitors"],
    known=["holiday"],
)
assert direct.training_rows == (26, 24, 22)
calendar = direct.make_future_dataframe()
future = calendar.assign(holiday=0, known_at="2024-01-01")
print(direct.get_missing_future(future.iloc[1:]))
print(direct.predict(future=future))
```

- `static` values are numeric and constant within each ID.
- `categorical` names other static columns with string or integer labels.
  Each observed level gets a one-hot column, in the order shown by
  `direct.categories`. Use this for a few shared attributes such as region.
  A unique code for every customer can make a dense design too large.
- `past` uses the last observation at each forecast cutoff. Use `direct`
  or `stacked` for multiple steps so later predictions never need a guess
  for tomorrow's visitors.
- `known` uses the target date's value. Provide `known_at` for both
  training and prediction. The time must precede the forecast origin.
  If a historical value was announced too late for a lead, that training
  example is excluded. Use the version originally announced.
- Optional `available_at` gives the release time of the observation.
  A training example is skipped while any observation in its input
  history is still unpublished. Every historical value must be released
  before the current forecast origin. For regular publication delays,
  use the [delay bridge in run or predict](regression.md#work-with-publication-delays).

`predict` leaves the fitted state unchanged. `update` takes consecutive
observed rows for all IDs and advances lag features. It retains the fitted
weights, scales and categories. Supply the same static columns in updates.
Changes to an ID's attributes and unknown labels are rejected. Fit again
when adding a new ID or changing its attributes.

## Give every weekday its own column

The regression follows the week with one smooth wave. If single days stand out,
such as a busy Saturday before a quiet Sunday, add one input per weekday.

```python
def weekdays(table):
    days = table["ds"].dt.day_of_week
    return table.assign(**{f"day_{day}": days == day for day in range(7)})


weekly = forecast.fit_regression(
    weekdays(data),
    horizon=3,
    known=["holiday", *(f"day_{day}" for day in range(7))],
)
print(weekly.predict(future=weekdays(future)))
```

On simulated sales of six stores with busy Fridays and Saturdays, this lowered
the mean absolute error from 2.47 to 1.97. Tree models often do as well without
these columns, so compare both on your data with `forecast.run`. In Polars,
`date_features=["weekday"], date_encoding="one_hot"` adds the same columns.

## Use LightGBM, XGBoost or CatBoost

Any regressor that scikit-learn can clone can replace the default ridge.
That includes `LGBMRegressor`, `XGBRegressor` and `CatBoostRegressor`.
Install the library first, for example with `python -m pip install lightgbm`.

```python
from lightgbm import LGBMRegressor

trees = LGBMRegressor(n_estimators=200, n_jobs=1, verbose=-1)
recipe = forecast.regression(
    trees, strategy="direct", lags=(4, 2, 1), windows=(), ewm=(),
    calendar=False, scale=False,
)
learned = forecast.fit_regression(
    "examples/daily.csv", recipe, horizon=2
)
print(learned.predict())
```

```text
  unique_id         ds     origin  horizon  reference  prediction
0      east 2025-04-07 2025-04-07        1       83.0   74.333228
1      east 2025-04-08 2025-04-07        2       83.0   79.455758
2      west 2025-04-07 2025-04-07        1      123.0  112.338904
3      west 2025-04-08 2025-04-07        2      123.0  112.540843
```

With these options the trees see nothing but the listed lags and your own
columns, as in the global LightGBM, XGBoost and CatBoost models of Darts.
Leave them out to add rolling means, calendar features and target scaling.
Trees need more rows than ridge does. Compare both on later dates. To choose
the number of trees from held-out dates, see
[boosting with validation](boosting.md).

## Fit only the leads you need

For a shop that restocks tomorrow and three days from now, use `[1, 3]`.
The forecast grid skips day two. A stacked fit learns from all 26 one-day
and 22 three-day examples in one regression, with the lead as a feature.

```python
shared = forecast.fit_regression(
    data,
    forecast.regression(strategy="stacked"),
    horizon=[1, 3],
    categorical=["region"],
    past=["visitors"],
    known=["holiday"],
)
assert shared.training_rows == (48,)
assert shared.categories == {"region": ("coastal", "urban")}
dates = shared.make_future_dataframe()
plan = dates.assign(holiday=0, known_at="2025-01-01")
print(shared.predict(future=plan))
```

`horizon=3` fits every lead through day three. Use `strategy="direct"`
to train separate regressors at the requested leads. Each selected lead
needs at least one eligible training example across the shops. Both
strategies accept a smaller prediction horizon as a cutoff. For `[1, 3]`,
`make_future_dataframe(2)` and `predict(2, future=...)` use day one only.
The forecast origin remains the first unobserved date even if your list
starts at a later lead. Recursive models require a contiguous horizon and
can predict beyond the default length.

Longer histories contribute more examples. Compare forecasts against
local models and a seasonal baseline on later dates before deciding
which series to pool. See [regression settings](regression.md) for custom
estimators, lags, rolling windows and exponential averages. Compare
[weekly and hourly results on 773 M4 series](compare-global.md).
