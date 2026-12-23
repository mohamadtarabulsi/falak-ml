# Train a shared model with seasonal and expanding features

Suppose you need forecasts for stores that opened on different days.
`lag_regression` learns from all eligible store histories and computes
each store's features separately. You can combine yesterday's sales, the
previous four matching weekdays, a trailing week and a long-run average.

```python
import pandas as pd
from falak_ml import forecast


def store(name, days, base):
    dates = pd.date_range(end="2025-01-31", periods=days)
    return pd.DataFrame({
        "unique_id": name,
        "ds": dates,
        "y": base + dates.day_of_week + dates.day % 3,
    })


sales = pd.concat([store("east", 56, 30), store("west", 35, 20)])
features = dict(
    lags=(1, 7),
    rolling=(7,),
    seasonal=((7, 4),),
    expanding=True,
    ewm=0.3,
)
model = forecast.lag_regression(**features)
fitted = forecast.fit_regression(sales, model, horizon=7)
assert fitted.training_rows == (35,)
print(model.spec.names)
print(fitted.predict())

observed = fitted.make_future_dataframe(1).assign(y=[36, 25])
fitted.update(observed)
print(fitted.subset(["east"]).predict(3))
```

The oldest seasonal input is 28 days back. East contributes 28 one-day
examples and west contributes seven. A store with exactly 28 days can
get a prediction using the shared weights. Each ID needs consecutive
observations at a common frequency through the same last date.

## Choose how to predict multiple leads

The default recursive model feeds each prediction back into a private
copy of the lag state. Calling `predict` twice gives the same inputs.
`update` advances the state with new observations without refitting.
Use `subset` for a few existing stores or `transfer` to initialize a new
store from its own history using the fitted weights.

For orders due tomorrow and in a week, fit only those two leads.

```python
direct = forecast.fit_regression(
    sales,
    forecast.lag_regression(strategy="direct", **features),
    horizon=[1, 7],
)
assert direct.training_rows == (35, 23)
print(direct.predict())
```

Both direct models use the same lag vector at prediction time.
`strategy="stacked"` trains one model on all 58 examples with an extra
lead column. For lead `h`, a series of length `n` with minimum history
`w` contributes at most `max(0, n - w - h + 1)` training examples.
The label for a one-day forecast is the first observation after the
input history. A seven-day label is six observations later.

## Control the inputs

- `lags` selects individual observations. Set `lags=()` to omit them.
- `rolling` and `seasonal` default to mean and sample standard deviation.
  `expanding=True` defaults to the mean of all past observations.
  `statistics=("mean", "std", "min", "max", "sum")` selects the same
  statistics for all three. Sample deviation requires two observations.
- `quantiles=(0.1, 0.9)` adds linearly interpolated quantiles for fixed
  windows. Leave `expanding` off when using quantiles.
- `offset=2` ends a rolling, expanding or exponentially weighted feature
  two periods ago. It ends a seasonal window two seasons ago. Point lags
  keep their specified ages.
- `ewm=0.3` puts 30% weight on the newest eligible value and 70% on the
  previous average. The first observation seeds the average.
- The default estimator standardizes feature columns and fits ridge
  regression. Pass a scikit-learn regressor as the first argument to
  change it. Set `calendar=False` to omit calendar cycles. `scale=True`
  standardizes each store's targets using its full fitting history before
  computing lags. Those scales stay fixed across updates.

The fit groups histories by length and computes features in batches.
Prediction and updates keep a bounded tail for fixed windows and running
statistics for expanding and exponential averages. Each step reduces
only the requested windows. To inspect the features for one store at a
time, use [lag_features](lags.md) with the same settings.

For [published inputs](global.md), `fit_regression` skips a historical
example if any earlier observation in that series has `available_at`
on or after its forecast origin. This check covers the whole history
even if you select a short window. A target-date covariate must also
have `known_at` strictly before that origin. All observations supplied
to a fit or update must be released before the next forecast. For
aligned panels, you can also pass the model to the
[forecasting runner](regression.md) to evaluate it at multiple origins.
