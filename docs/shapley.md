# Break a forecast into contributions

Use `shapley` to see how much each input group contributed to a particular
forecast. It refits your forecaster on different combinations of inputs and
shares the effects of interactions across groups. Contributions have the same
units as the forecast and can be negative. For a comparison of accuracy and
direction on held-out observations, use [explain](explain.md).

## What moved tomorrow's order?

Suppose a shop forecasts tomorrow's sales as the average of the last two days,
adjusted for a planned promotion. The shop sold 90, 100 and 120 units on
consecutive days and expects a 20% lift tomorrow.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import shapley


def orders(history, future, *, freq):
    """Forecasts a single shop's orders from recent sales and planned lift."""
    recent = history["y"].tail(2).mean()
    return future.assign(prediction=recent * (1 + future["lift"]))


sales = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=4),
        "y": [90, 100, 120, np.nan],
        "lift": [0, 0, 0, 0.2],
        "known_at": pd.Timestamp("2024-12-15"),
    }
)
result = shapley(
    sales,
    {"shop": orders},
    horizon=1,
    known=["lift"],
    lag_groups={"recent sales": [1, 2]},
    future_groups={"promotion": ["lift"]},
)
print(result.contributions[["group", "contribution"]].to_string(index=False))
rows = result.predictions
np.testing.assert_allclose(rows.baseline + rows.attribution_sum, rows.prediction)
```

| Inputs restored | Orders |
| --- | ---: |
| Neither, using 90 for both sales and no lift | 90 |
| Recent sales only | 110 |
| Promotion only | 108 |
| Both | 132 |

Restoring recent sales first adds 20 units. Restoring sales after the promotion
adds 24. Averaging the two orders gives **22 units from recent sales**. The
promotion adds 18 or 22 units, averaging **20 units from the promotion**.
The breakdown is **90 + 22 + 20 = 132**. These numbers explain the model's
response to the inputs. Estimating the effect of running a promotion on actual
sales would require a separate causal analysis.

## Choose a reference

Each group spans the panel. The model sees the same dates and series on every
call. Values come from the same series, and inputs outside the groups keep
their original values. The baseline is the forecast with every selected group
replaced according to these rules.

| Argument | Replacement |
| --- | --- |
| `lag_groups` | Each target observation uses the closest earlier observation outside **all** selected lags. Lag 1 is the final training row. Keep at least one observation before the oldest selected lag. |
| `feature_groups` | Delay the selected training covariates by one period, keeping each series' initial value. |
| `future_groups` | Carry each selected covariate's original final training value through any publication gap and the forecast horizon. |

With no groups specified, only lag 1 is explained. Give each group a distinct
name. A lag or column can appear only once per argument. Training and future
values of the same covariate can belong to separate groups. When a set of
columns must change together, such as indicators for one category, put them
in the same group.

The forecast origin is the first date to predict. The training panel ends
before the first target unavailable at that origin. Supply `available_at` for
delayed targets and `known_at` for covariates in `known`. All supplied inputs
must be published strictly before the origin. Future covariates need values
through the entire horizon, including rows where `y` is missing. The model
also predicts any gap between training and the origin, but only the requested
horizon appears in the result.

## Estimate contributions over several dates

```python
from falak_ml.forecast import regression

history = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=90),
        "y": 40 + np.arange(90) % 7 + np.arange(90) / 10,
    }
)
audit = shapley(
    history,
    {"ridge": regression()},
    horizon=2,
    windows=3,
    live=False,
    lag_groups={f"lag {i}": [i] for i in range(1, 8)},
    method="permutation",
    permutations=16,
    seed=42,
)
print(audit.method, audit.evaluations)
print(audit.contributions.groupby(["horizon", "group"]).contribution.mean())
np.testing.assert_allclose(audit.predictions.residual, 0, atol=1e-10)
```

By default, `shapley` explains the next forecast. Setting `windows` adds
historical forecasts, spaced by `step` periods or by the horizon if omitted.
Use `live=False` to keep only those historical dates. Join `predictions` to
`contributions` on `model`, `unique_id`, `origin`, `ds` and `horizon`. The
`reference` column records the last observed target. The `baseline` column
records the model's forecast after replacement.

## Plan the cost

Every distinct subset costs one model call per origin. A call covers all
series and leads. Use deterministic models that fit from scratch on each call.
Each contribution includes the effect of changing the training data on the
fit itself. For a pooled model that can include effects across series.

* `method="exact"` evaluates all `2**g` subsets for `g` groups, up to ten groups.
  It averages the increase from restoring a group over every possible order.
* `method="permutation"` samples complete orders, with 32 draws by default.
  It uses at most `min(2**g, 2 + permutations * (g - 1))` calls per model and
  origin. Repeated subsets reuse their forecasts.
* `method="auto"` uses exact values through six groups, then samples orders.

The returned `evaluations` count is per model and origin. The same orders are
used across models and origins for a given seed and group ordering. Each order
starts at the baseline and ends at the original prediction, so even a single
draw should leave only rounding error in `residual`. Check individual
contributions across seeds or increase the number of draws to assess sampling
variability.
