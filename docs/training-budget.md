# Limit the rows used to train a pooled regression

For a quick comparison across many series, start with a small training
budget. Increase it for the final fit. Compare both runs on the same held-out
dates to see how much the smaller sample costs in accuracy.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

panel = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": pd.date_range(end="2025-03-01", periods=size),
                "y": np.arange(size, dtype=float) ** 2,
            }
        )
        for name, size in [("north", 90), ("west", 48), ("south", 62)]
    ],
    ignore_index=True,
)
model = forecast.regression(
    strategy="stacked", lags=(1, 7), windows=(), ewm=()
)
prepared = forecast.preprocess_regression(
    panel,
    model,
    horizon=3,
    training_budget=forecast.TrainingBudget(
        max_num_items=2, max_num_samples=45, seed=233
    ),
)
assert len(prepared.to_frame()) == 45
trained = prepared.fit()
assert len(trained.predict()) == 9

scored = forecast.regression_backtest(
    panel, {"stacked": model}, horizon=3, windows=2,
    training_budget=forecast.TrainingBudget(max_num_samples=45, seed=233),
)
assert len(scored.predictions) == 18
```

To keep the limit with a model, pass it to `forecast.regression`,
`forecast.lag_regression` or `forecast.model`. `Predictor`, `forecast.run` and
saved files then use it too:

```python
limited = forecast.regression(
    strategy="stacked",
    training_budget=forecast.TrainingBudget(max_num_samples=45),
)
```

`Predictor` presets limit each forest to 100,000 rows and each set of boosted
trees to 1,000,000. Smaller panels train on every row.

Both fitting and rolling evaluation keep each series' own start date.
Use a shared end date and a complete calendar from each first observation.
A backtest repeats the selection inside each refit using the examples
available at that cutoff. Omit either limit to leave it unbounded.

- Direct forecasting draws up to the row limit **per lead**. Recursive
  forecasting trains a single one-step model. A stacked model shares one
  limit across all leads.
- The draw covers the whole history of each series, old and recent rows
  alike. Pass a shorter history to train on recent rows only.
- Selection is without replacement. Each estimator needs at least one
  positively weighted example per lead. If a draw misses a lead, a greedy
  pass looks for series that cover the most outstanding leads. Raise the
  item limit if this pass cannot find a cover.
- The limits apply to the final training matrix. Falak still evaluates
  availability, transforms and feature histories before sampling, and can
  predict all three series in this example. The limits do not bound total
  memory usage.
