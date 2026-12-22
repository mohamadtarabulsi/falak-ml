# Pool series that finish on different dates

Suppose one store has reported through January 20 and another through January 25.
You want the next three days for each store. The January 21 forecast can learn
from both stores through January 20. The January 26 forecast can also learn
from the second store's next five days. Each fit sees only observations
released before its own issue time.

```python
import pandas as pd

from falak_ml.forecast import regression, scores
from falak_ml.forecast.staggered import (
    backtest_staggered,
    predict_staggered,
)

sales = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": store,
                "ds": pd.date_range("2025-01-01", periods=days),
                "y": [base + i + 8 * (i % 7 == 4) for i in range(days)],
            }
        )
        for store, days, base in [("north", 20, 30), ("south", 25, 50)]
    ],
    ignore_index=True,
)

model = regression(strategy="direct")
past = backtest_staggered(sales, model, horizon=3, windows=2)
print(scores(past, by=["unique_id"]))
next_days = predict_staggered(sales, model, horizon=3)
print(next_days[["unique_id", "origin", "ds", "prediction"]])
assert next_days.origin.dt.day.tolist() == [21, 21, 21, 26, 26, 26]
```

Each ID needs an uninterrupted sequence of observed targets on the same
frequency, such as daily `freq="D"` or month-start `freq="MS"`. Histories
can start and finish independently. Rows may be unordered. Pass a DataFrame
or a CSV path. The functions infer the next date
from each ID's last observation. Leave future rows out of the input history.

## What gets pooled

Each distinct issue time triggers a new fit using every eligible series,
including older histories. A series that starts later contributes nothing
until it has enough released rows for the model's lags. The fit learns
scaling and categorical levels anew at that cutoff. The implementation
never invents targets between a series' end and another series' issue time.

Use `regression` or [`lag_regression`](pooled-lags.md). Recursive models train
one step ahead. Direct models fit a separate estimator per required lead.
Stacked models share one estimator across the required leads. There must be
at least one eligible training example per fitted lead across the pool.
Every requesting ID needs enough observations for its own lag features.

To pool windows with a [neural model](neural-panel.md), [install
PyTorch](neural.md) and use the same calls. Each fit needs at least
`context + block_size` released rows per participating series. Models
with internal validation require a common training end at each fit.
Leave `validation_windows=0` for different training ends.

```python
from falak_ml.forecast import neural

recipe = neural("gru", context=7, block_size=3, epochs=2)
tested = backtest_staggered(sales, recipe, horizon=3, windows=2)
print(scores(tested, by=["unique_id"]))
predictions = predict_staggered(sales, recipe, horizon=3)
assert predictions.origin.dt.day.tolist() == [21, 21, 21, 26, 26, 26]
```

These functions return point predictions. To draw paths or request
quantiles from a fixed neural fit, see [pooled neural models](neural-panel.md).

## Publication delays and features

Timestamps are interpreted in UTC. A target is available by default one
nanosecond before the next period. Set `available_at` to its actual release
time if different. A delay stops that ID's training history at its last
uninterrupted sequence of releases strictly before the issue time. This
rule applies to donors as well as the series receiving a forecast.

For example, if January 19 is first reported at midnight on January 21, a
January 21 forecast uses observations through January 18 even if January 20
has arrived. The two missing steps count toward the effective model lead.
Recursive forecasts predict through both steps and direct forecasts start
at lead three. Output starts on January 21 with `horizon=1`, `bridge=2`
and `train_end` January 18. `n_train` counts that ID's released history rows.
`reference` is the last released target in that history.

With regression, the same bridge shifts each historical example's
release check. A two-day gap means a lag ending January 18 must have
arrived before January 21. The historical target date and lag values
stay fixed. Different gaps can require separate fits at one issue time.

- Add a second row for a date whose target is corrected later, with its own
  `available_at`. Each forecast uses the newest value released before its
  issue time. See [corrected sales](published-data.md#sales-that-are-corrected-later).
- Use `known=["price"]` for numeric target-date features. Supply a
  `known_at` timestamp for each row. For prediction, pass `future=` with
  exactly the requested ID and date pairs, the features and `known_at`.
  Omit `y`. For backtests, features come from the input rows. Every feature
  used in a forecast must have been released strictly before that issue
  time, including any needed by recursive steps during a delay.
- Use `static=["floor_area"]` or `categorical=["region"]` for constant
  attributes known from the start of each series.
- Use `past=["traffic"]` for numeric observations released alongside the
  target. With regression, choose direct or stacked forecasts if any
  effective lead exceeds one. Neural models use only the released context
  for past observations.

## Evaluating forecasts

The last backtest window ends at each ID's own last observation. Earlier
windows move back by `step` periods, defaulting to `horizon`. Overlapping
windows retain separate predictions for the same target at different
origins. Historical rows include `actual` and `available_at` for evaluation.
When selecting models for an earlier issue date, filter evaluation rows
to releases strictly before that date.

The number of fits grows with the number of distinct origins. For a
shared end date and repeated predictions from one saved model, use
[`fit_regression`](global.md). For separate models or different frequencies
per series, use [`run_independent`](independent.md).
