# Fit time encoders inside each forecast window

Suppose two stores follow the same weekly schedule but started trading
on different days. Use a cyclic pair for weekday, a calendar field for
month and a custom indicator for the last three days of each month.
Position tracks the number of steps from the end of training.

## Compare models with fresh features at each origin

```python
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=120)
store = pd.DataFrame({
    "unique_id": "north",
    "ds": dates,
    "y": 20 + 8 * (dates.day_of_week < 5) + 6 * (dates.days_in_month - dates.day < 3),
})


def closing_days(date):
    return date.days_in_month - date.day < 3


encoder = forecast.SequentialEncoder(
    cyclic=("weekday",),
    calendar=("month",),
    position=True,
    custom={"closing_days": closing_days},
)
models = {
    "weekly": forecast.seasonal(7),
    "ridge": encoder.wrap(forecast.regression(calendar=False)),
}
result = forecast.run(store, models, horizon=7, windows=4)
print(result.leaderboard)
```

The wrapped model receives five numeric columns on both history and future
rows. It gets `time_weekday_sin`, `time_weekday_cos`, `time_month`,
`time_position` and `time_closing_days`. Use a model that consumes known
covariates. Set its own `calendar=False` to avoid duplicating fields.

`wrap` fits on the released history supplied by `run` or `backtest`, then
encodes the entire forecast grid including any gap while waiting for labels.
It preserves the release times of other known features. Supply those columns
and their `known_at` timestamps through the horizon and list them in the
runner's `known` argument. Generated columns need no entry in `known`.
With a neural recipe that reserves validation blocks, the encoder fits
before the first validation origin and excludes any pending labels there.

## Forecast every week without training again

A [`Predictor`](predictor.md) accepts the same wrapped model. It fits the
features and the regression once, then uses them for later forecasts.

```python
new = store["ds"] >= "2025-04-24"
predictor = forecast.Predictor(horizon=7)
predictor.fit_single(store[~new], models["ridge"])
print(predictor.predict()["prediction"].round(1).tolist())
predictor.update(store[new])
print(predictor.predict()["prediction"].round(1).tolist())
```

```text
[28.0, 26.7, 20.8, 20.6, 33.5, 34.5, 33.1]
[26.2, 25.4, 20.6, 19.1, 28.3, 30.5, 30.4]
```

`update` adds the new sales to the lags and keeps the coefficients.
`refit_full()` trains again on everything. [`Predictor.save`](persistence.md)
stores the features and your functions with the model.

## Reuse the same transformations for neural inference

For a trained network keep its fitted encoders with the model. Here both
stores share known calendar fields. An additional position channel feeds
only the observed context of the network.

```python
history = pd.concat(
    [store, store.tail(90).assign(unique_id="south")], ignore_index=True
)
recipe = forecast.neural(
    "gru", context=14, block_size=7, validation_windows=2,
    epochs=3, calendar=False,
)
holdout = dict(validation_windows=2, block_size=7)
known = forecast.SequentialEncoder(cyclic=("weekday",)).fit(history, **holdout)
past = forecast.SequentialEncoder(position=True).fit(history, **holdout)
observed = past.transform(known.transform(history), past=True)

trained = recipe.fit(observed, known=known.columns, past=past.columns)
schedule = known.future(trained.future_frame(observed, horizon=7))
predictions = trained.predict(observed, horizon=7, future=schedule)
print(predictions.head())
```

Match the recipe's `validation_windows` and `block_size` when fitting manually.
For the next forecast, call the same fitted encoders on the updated history
and new grid. See [neural forecasting](neural.md) for installation and
checkpoint usage.

## Restore the feature scale after a restart

Save each fitted encoder alongside the model. A neural checkpoint stores
weights and channel names. The encoder files keep the feature order, means,
divisors, frequency, time zone, position anchor and latest release used in
fitting. They contain no targets or training rows. Use a persistent directory
in production.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    path = Path(folder)
    trained.save(path / "model.npz")
    known.save(path / "known.json")
    past.save(path / "past.json")

    model = forecast.load_neural(path / "model.npz")
    schedule_encoder = forecast.FittedEncoder.load(path / "known.json")
    context_encoder = forecast.FittedEncoder.load(path / "past.json")

inputs = context_encoder.transform(schedule_encoder.transform(history), past=True)
grid = model.future_frame(inputs, horizon=7)
future = schedule_encoder.future(grid)
restarted = model.predict(inputs, horizon=7, future=future)
pd.testing.assert_frame_equal(restarted, predictions)
```

The network still needs recent observations as context. Only the original
encoder fit can be skipped. Use the matching model and encoder files from a
trusted source, with the same time zone rules. The versioned JSON format
records UTC timestamps as integer nanoseconds. Avoid editing them in tools
that round large integers. Loading checks the schema and scales but cannot
detect a valid file from a different training run.

An encoder with your own function, such as `closing_days`, is saved as
Python objects. Load it with `FittedEncoder.load(path, trusted=True)` in a
program that defines or imports the same function. With `data_only=True`,
saving raises `ValueError` instead. See [saving any
model](persistence.md#save-any-model).

## What gets fitted

- `fit` accepts observed rows or a prepared panel. A panel supplies its
  frequency and labeled rows. For raw rows specify `freq` for any grid
  other than daily. The default release cutoff is the first grid date
  after the latest observation. To account for publication delays, pass
  an explicit `origin` and only rows released strictly before that time.
- `scale=True` uses one mean and population standard deviation per feature
  across all training rows. Longer series contribute more rows. A constant
  feature uses a divisor of one. The fitted `center`, `scale` and `columns`
  tuples use the same order. With `scale=False`, the position of the last
  training date is zero and the next two steps are one and two.
- Calendar features follow the [time feature conventions](time-features.md).
  Position counts UTC grid steps, including monthly or quarterly steps.
  `timezone` controls calendar fields and custom functions. Each function
  receives one timezone-aware local timestamp and must return one finite
  number determined from the timestamp alone. Avoid reading future outcomes
  or schedules published later from inside a function. Training warns when a
  function [gives answers away](input-leaks.md#check-your-own-date-functions).
- `transform` and `future` retain input order and raise `known_at` to the
  later of its existing value and the last release used to fit the encoder.
  `past=True` leaves that field unchanged for channels observed with the
  target. Keep these channels out of `known` and the future grid.
  Use `wrap` on a fresh training recipe for rolling tests. Scaling the
  entire dataset once would include later dates in earlier windows.
