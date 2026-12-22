# Update a transformed regression and forecast a new series

Consider a daily count model trained on two stores. Counts must stay
nonnegative. You can enforce that rule as the model forecasts, then bring in
actual sales to advance its calendar. A third store with its own history
can reuse the fitted regression.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast


def store(name, count, base):
    day = np.arange(count)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range(end="2025-03-31", periods=count),
            "y": base + day // 10 + day % 7,
        }
    )


history = pd.concat(
    [store("west", 75, 20), store("east", 60, 35)], ignore_index=True
)
recipe = forecast.transform(
    forecast.regression(lags=(1, 7), windows=(7,)),
    log1p=True,
    differences=(1, 7),
    scale="robust",
)
model = forecast.fit_regression(
    history, recipe, horizon=7, keep_last_n=6, fitted=True
)


def count_rule(prediction):
    return prediction.clip(lower=0).round()


week = model.predict(after_predict=count_rule)
assert len(week) == 14 and (week.prediction >= 0).all()
assert model.retained_history == 6

# This branch uses observations at the new store through March 31.
branch = model.transfer(store("north", 40, 12))
north_week = branch.predict(after_predict=count_rule)
assert north_week.unique_id.unique().tolist() == ["north"]

observations = model.make_future_dataframe(1).assign(y=[38, 26])
model.update(observations)
assert model.origin == pd.Timestamp("2025-04-02")
assert branch.origin == pd.Timestamp("2025-04-01")
```

## Where the rule runs

- `before_predict` receives the design matrix, including transformed lag
  features. `after_predict` receives predictions in the original target
  units, indexed by `unique_id`, `ds` and `horizon`. Return a numeric Series
  with the same index and finite values. Use only information available at
  the forecast origin.
- Recursive regression encodes each adjustment through the fitted target
  transform and uses it to advance both lag features and the observations
  needed to undo differences. A recursive rule must respect the transform
  domain, such as positive counts for Box-Cox or values above −1 for
  `log1p`. These changes live only for the current prediction call.
- Direct regression calls the rule once per lead. Stacked regression calls
  it once on the whole forecast. Each adjustment changes only the selected
  output. Differencing needs all leads starting at one to recover levels.

## What changes with new observations

`update` advances the original model in place. Provide consecutive
observations for every current ID, starting at the forecast origin. Model
weights, transformation parameters and selected difference orders stay
fixed. Use `subset` first to work on a separate branch. The
[history cap](keep-last.md) applies to transformed lag values and fitted
diagnostic dates. Each difference order keeps the extra values required
for its inverse.

`transfer` creates a [separate model for new IDs](transfer.md). It keeps the
regression weights, feature schema, category vocabulary and any fitted
global target transformer. For each new ID it estimates local Box-Cox
parameters, difference orders and scales as requested by the
[recipe](transforms.md). Supply enough observations for every difference
order and a full feature window. Series may start on different dates but
must end together. The new origin must be at least as late as the source
origin.

For both operations, publish every observation and known feature strictly
before the resulting origin. Supply `available_at` for delayed targets and
`known_at` for known covariates. These checks include observations that
differencing later removes.
