# Score the decision a forecast drives

A warehouse sends one truck to supply two stores for three days. If the load
is too small, dispatching a second truck costs $40 plus $3 per missing unit.
Leftover units cost $1 each. Store-level errors can offset one another when
the stores share stock. Calculate the total load first, then charge the fee.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

daily = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=28),
        "y": [4, 3, 5, 5, 6, 7, 3] * 4,
    }
)
demand = pd.concat(
    [
        daily.assign(unique_id="east"),
        daily.assign(unique_id="west", y=daily.y + 1),
    ],
    ignore_index=True,
)
models = {"last": forecast.seasonal(1), "weekly": forecast.seasonal(7)}
history = forecast.backtest(demand, models, horizon=3, windows=3, level=None)


def dispatch_cost(actual, load):
    shortage = actual - load
    return np.where(shortage > 0, 40 + 3 * shortage, np.abs(shortage))


def fee(rows):
    return dispatch_cost(rows.actual, rows.prediction)


def savings(rows):
    return dispatch_cost(rows.actual, rows.benchmark) - fee(rows)


report = forecast.custom_scores(
    history,
    metrics={
        "cost": fee,
        "saved": savings,
        "worst": lambda rows: fee(rows).max(),
    },
    aggregate=("unique_id", "horizon"),
    baseline="last",
    as_of="2025-01-29",
)
print(report.sort_values("cost"))
assert report.n.tolist() == [3, 3]
assert report.n_targets.tolist() == [18, 18]
assert report.set_index("model").loc["weekly", "cost"] == 0
```

Each **cost** is the mean fee per dispatch. **saved** is positive when the
forecast costs less than the last-value benchmark. **worst** is a scalar
calculated over all three dispatches. Each dispatch combines six forecasts
from the same origin, giving three scored decisions per model (`n`) and
18 underlying forecast rows (`n_targets`). Overlapping windows count each
forecast decision separately.

If each store instead manages its own three-day supply, retain the store key.
To see the cost for every store and dispatch, group the resulting losses.

```python
store_costs = forecast.custom_scores(
    history,
    metrics={"cost": fee},
    aggregate=("horizon",),
    by=("unique_id", "origin"),
    as_of="2025-01-29",
)
assert store_costs.n.eq(1).all()
assert store_costs.n_targets.eq(3).all()
```

## Choose what to combine

- Omit `aggregate` to score individual rows. Use `by` to report separate
  results by any retained key among `unique_id`, `origin` and `horizon`.
- Use `aggregate=("unique_id",)` for one combined forecast per date and
  origin. All series must cover the same origins, leads and target dates.
- Use `aggregate=("horizon",)` for one forecast per series and origin.
  Every such window must contain all leads from one to the maximum.
  Series can start or end at different times.
- Combine both for a single forecast per origin. Origins always remain
  separate during reduction.

The default reduction sums actuals and predictions separately before applying
the metric. Choose `reduction="max"` for peak load or use `"min"`, `"mean"`
or a deterministic function such as `np.median`. Custom reducers receive a
one-dimensional numeric array ordered by series ID, origin and lead. They
must return a finite scalar. A reducer also applies to the benchmark and
last-observed reference when present. Sum only components in compatible
units. Combining a total with its own components would double count demand.

## Write a metric

Each callback receives a fresh DataFrame with a positional index and the
retained keys. It contains `actual`, `prediction`, `n_targets`, normalized
`weight`, the last target date `ds` and the latest release `available_at`.
Set `baseline` to add `benchmark`, the named model's prediction on the same
keys. A common `reference` column is included when present in all inputs.
Use only this table and fixed policy parameters in your metric.

Return one finite number per row, in input order, for automatic weighted
averaging. A returned Series must preserve the index. For a group statistic
such as a ratio of totals, return a single finite number and apply
`rows.weight` yourself if needed. Weights are proportional to
`series_weight` times `horizon_weight`, normalized within each report group.
Zero-weight observations are excluded. Only retained axes can carry weights.

## Compare released outcomes

Pass more backtests as positional arguments to compare distinct models on
the same forecast grid. Point predictions are used directly. Quantile inputs
must include 0.5. Samples use their marginal median. A sum of marginal medians
can differ from the median of a joint total.

The schedule and training cutoffs are checked across models. Supply `as_of`
to include only decisions whose **entire** set of labels was released
strictly before that UTC timestamp. If one store reports late, its whole
shared dispatch stays out of the score. Without a cutoff all outcomes must
be available. The scorer rejects partial grids and conflicting released
truth. It cannot police a callback's access to external data.

For standard point and probabilistic measures see
[weighted scores](weighted-scores.md). For cost-optimal orders under a
forecast distribution see [inventory decisions](inventory.md).
