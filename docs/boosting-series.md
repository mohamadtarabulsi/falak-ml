# Choose the boosting round by store and date

A few large stores can dominate the average error in a panel. Pass
`series_metric` to [rolling validation](boosting-cv.md) to compare rounds
using an error per store or a cost function that knows the store and
target date. The same scoring rules work with `fit_boosted_cv` and
`fit_polars_boosted_cv`. Choose one rule before opening the final holdout.

## Give stores equal influence

Run `python -m pip install "falak-ml[forecast]" 'lightgbm>=4.6,<5'`.
In this example
the second store sells ten times as many units. Select rounds by each
store's mean absolute percentage error (MAPE) and check one untouched
week in the original units.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import fit_boosted_cv

days = pd.date_range("2025-01-01", periods=98)
orders = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": store,
                "ds": days,
                "y": size * (10 + days.day_of_week + np.arange(len(days)) % 4),
            }
        )
        for store, size in [("airport", 1), ("downtown", 10)]
    ],
    ignore_index=True,
)
train = orders.loc[orders.ds < days[-7]]
holdout = orders.loc[orders.ds >= days[-7]]
run = fit_boosted_cv(
    train,
    windows=3,
    horizon=7,
    rounds=25,
    learning_rate=0.25,
    eval_every=5,
    series_metric="mape",
)
print(run.history[["iteration", "validation_mape"]])
check = run.predict().merge(holdout, on=["unique_id", "ds"], validate="1:1")
assert len(check) == 14
print((check.prediction - check.y).abs().groupby(check.unique_id).mean())
```

- `"mape"` averages the absolute error divided by the absolute actual
  value within each series, then averages the series scores. A value of
  0.12 means 12%. A scored target of zero raises an error.
- `"rmse"` combines mean squared errors across series before taking the
  square root. It measures errors in the original units.
- Each series has equal influence by default, even if some dates are
  missing from the score. With `sample_weight`, the sum of a series'
  retained observation weights determines its influence. Within a series,
  only `horizon_weight` changes the relative importance of included dates.
  Zero weights exclude rows. These rules match MLForecast's per-series
  reductions when all leads have equal weight.
- Scores are calculated separately at each origin. `fold_weight` controls
  the final average across origins. Lower is better. The first minimum
  wins a tie. The training objective stays unchanged.

## Price a weekend shortage

Suppose a missed sale at the airport costs four times as much on a
weekend. A callback can express this without putting the cost rule into
the input features.

```python
def shortage_cost(actual, prediction, ids, dates, *, weight_series=None):
    busy = (ids == "airport") & (dates.dt.day_of_week >= 5)
    delta = actual - prediction
    cost = np.where(busy & (delta > 0), 4, 1) * delta.abs()
    return np.average(cost, weights=weight_series)


priced = fit_boosted_cv(
    train,
    windows=3,
    horizon=7,
    rounds=25,
    learning_rate=0.25,
    eval_every=5,
    horizon_weight=[2, 2, 1, 1, 1, 1, 1],
    series_metric=shortage_cost,
)
print(priced.history[["iteration", "validation_custom"]])
assert priced.best_iteration == priced.history.loc[
    priced.history.validation_custom.idxmin(), "iteration"
]
```

The callback receives four aligned pandas Series, even for Polars input.
Falak passes `weight_series` by keyword only when observation or lead
weights are configured. Each entry contains their product, up to a common
scale for extreme values. The callback chooses how to group and weight
observations. Return one finite real loss for the whole window.

Leave `metric`, `direction` and `direction_penalty` at their defaults
when supplying `series_metric`. The existing `metric` callback still
receives three arrays, with normalized row weights. Both callback styles
run once per evaluated round and window. Per-lead diagnostics in pandas
include named losses and skip custom callbacks.
