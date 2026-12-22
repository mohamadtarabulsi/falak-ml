# Use different lags and publication times for each input

Suppose a shop reports stock counts the next morning and announces prices
a week ahead. When orders close at midnight, yesterday's closing stock is
unavailable. The last two published prices for the upcoming days can still
help predict demand.

`covariate_regression` fits a separate pooled regression for each lead.
The example below compares it with a target-only baseline. Six days stay
out of the comparison for three final two-day holdout windows.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(77)
dates = pd.date_range("2025-01-01", periods=122)
stock = rng.integers(30, 65, len(dates))
price = rng.uniform(8, 12, len(dates))
drivers = pd.DataFrame(
    {
        "ds": dates,
        "stock": stock,
        "stock_known_at": dates + pd.Timedelta(32, "h"),
        "price": price,
        "price_known_at": dates - pd.Timedelta(7, "D"),
    }
)
sales = pd.DataFrame(
    {
        "ds": dates[2:120],
        "y": 95 + 0.4 * stock[:118] - 6 * price[2:120] + rng.normal(size=118),
    }
)
models = {
    "baseline": forecast.regression(lags=[1, 7]),
    "drivers": forecast.covariate_regression(
        drivers,
        lags=[1, 7],
        past_lags={"stock": [-2, -7]},
        future_lags={"price": [0, 1]},
    ),
}
rows = forecast.backtest(sales.iloc[:-6], models, horizon=2, windows=8)
print(forecast.compare(rows, reference="baseline", block_size=2))
trial = forecast.auto_forecast(
    sales, models, horizon=2, windows=8, holdout=3, level=None
)
print(trial.weights)
print(trial.holdout[["model", "n", "mae", "rmse"]])
print(trial.future[["ds", "prediction"]])
```

The last two price rows cover the next two days. The example generates
stock on those dates for convenience. Those values can be blank because
no requested stock lag reads them. To model several shops, add a matching
`unique_id` to both tables and keep one row per ID and date.

## Target lags alone

Leave out the table to forecast from past sales only. This continues the
example above.

```python
own = forecast.covariate_regression(lags=[1, 7])
print(own.predict(sales, horizon=2)[["ds", "prediction"]].round(1))
```

```text
          ds  prediction
0 2025-05-01        51.9
1 2025-05-02        51.9
```

The model's own `predict` trains every lead on the same rows, like
`multi_models=True` in Darts. `forecast.regression(strategy="direct")` also
gives the short leads the newest rows, whose later targets are still unknown.

## Reading the offsets

Each row uses one fixed reference date, the first target date after
the available history. For a Tuesday reference date at daily frequency,
the example gives every direct model these six inputs in order.

| Setting | Dates selected |
| --- | --- |
| `lags=[1, 7]` | Monday's sales and the preceding Tuesday's sales |
| `past_lags={"stock": [-2, -7]}` | Sunday's stock and the preceding Tuesday's stock |
| `future_lags={"price": [0, 1]}` | Tuesday's and Wednesday's prices |

Offsets count calendar steps in the runner's `freq`. Past offsets must be
negative. Future offsets can have either sign or be zero. Every lead uses
the same input dates, so requesting a longer horizon never silently reads
additional prices. If labels have a reporting delay, the reference date can
precede the first scored date. For example, if Monday's sales are still
unpublished on Tuesday, use price offsets `[1, 2]` for Tuesday and Wednesday.
The model estimates the intervening Monday as well.

## Publication rules

- Pass the targets and optional `available_at` to the runner. Leave its
  `known` argument empty. Bind the external table to the model once.
- A column named `price_known_at` takes precedence over a shared `known_at`.
  A future input requires one of these clocks. A past input with neither
  uses its observation date. Timestamps are compared in UTC.
- For every historical example, the model replays the current target
  reporting delay. It drops the example when any required input or the
  preceding target history was unpublished at that decision. Releases
  exactly at the decision are too late. Every series needs a usable
  example at every lead.
- Missing required keys or publication times are errors. Missing numeric
  values on released, requested inputs are errors too. At the final
  decision any late requested input stops the forecast.
- Use the values and timestamps actually published together. A later
  revision paired with the first release date would leak information.
  [`join_published`](published-data.md) picks the version known at each
  forecast. Rebuild the model when the schedule changes.

The default is standardized Ridge regression. Pass a cloneable scikit-learn
regressor as `estimator` to replace it. Custom estimators receive the
target lags, past inputs and future inputs in the supplied order, in their
original units. Scaling belongs in the custom estimator's pipeline.
