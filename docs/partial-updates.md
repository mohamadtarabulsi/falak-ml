# Forecast when series arrive at different times

Use `forecast.incremental_regression(fitted)` when one store reports today
and another is still closing yesterday's books. Each ID advances on its own
calendar. The fitted model keeps its original history and still requires
updates for every ID. The incremental copy shares its trained estimators.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast


def sales(store, start, stop):
    day = np.arange(start, stop)
    return pd.DataFrame({
        "unique_id": store,
        "ds": pd.Timestamp("2025-01-01") + pd.to_timedelta(day, unit="D"),
        "y": 25 + 0.2 * day + np.sin(day + len(store)),
    })


history = pd.concat([sales("east", 0, 40), sales("west", 5, 40)])
recipe = forecast.transform(
    forecast.regression(strategy="direct", lags=(1, 7), windows=(7,)),
    log1p=True,
    differences=(1, 7),
    scale=True,
)
model = forecast.fit_regression(history, recipe, horizon=[1, 3])
stores = forecast.incremental_regression(model)
stores.update(sales("west", 40, 42))
assert stores.origins["east"] == model.origin
assert stores.origins["west"] == model.origin + pd.Timedelta(days=2)
print(stores.predict()[["unique_id", "origin", "ds", "prediction"]])

batch = pd.concat([sales("central", 5, 42), sales("east", 40, 42)])
stores.update(batch, allow_new=True)
assert set(stores.origins) == {"east", "west", "central"}
snapshot = stores.snapshot()
assert snapshot.origin == stores.origins["east"]
```

## Arrival rules

- Each batch may contain one or more contiguous observations per ID. Start
  at `stores.origins[id]`, the next expected target date. Omitted series
  retain their previous lag history, target reference and inverse transform
  anchors. A failed update or addition leaves the entire stream unchanged.
- Every label's `available_at` must precede that ID's new origin, even if
  another ID has advanced further. Correct gaps or revisions before loading
  the batch. To replace prior observations, use
  [history replacement](replace-history.md) on a fitted model.
- Use `add` with previously unseen IDs and enough contiguous observations
  for the transforms and lags. Each new series must reach at least the
  initial model origin. The model retains its trained weights, category
  vocabulary and any shared fitted target transformer. New series estimate
  their own local transform parameters from their released histories.
- Pass `allow_new=True` to process both kinds of arrival in one table.
  Include the full initialization history for each new ID and only the new
  rows for active IDs. A failed initialization rolls back the whole batch.
  Leave the option off to catch misspelled IDs. Neither mode lets a new ID
  reuse a series reserved by the original fitted model.
- A mixed-origin result contains forecasts issued on different days.
  Compare issuance times before aggregating rows into totals.

## Known future inputs

When the fitted recipe uses known inputs, generate keys with
`stores.make_future_dataframe(ids=["east", "west"])`. Join the covariates
and `known_at` to those keys. Use `stores.get_missing_future(future, ids=...)`
to check for absent dates. Pass the same IDs to
`stores.predict(future=future, ids=...)`. Each `known_at` must precede the
relevant series origin. For sparse horizons, differencing can require
intermediate dates even if those predictions are omitted from the result.

The usual `before_predict` and `after_predict` callbacks run within each
origin, earliest first. The feature callback receives transformed inputs.
The output callback receives observed units and feeds adjusted values back
into recursive predictions.

## Saving state

Take a snapshot of IDs at a common origin with `stores.snapshot(ids=[...])`.
When all IDs have caught up, `stores.snapshot()` includes them all. Save
each snapshot with [save_regression](persistence.md) if its estimator and
transforms support the portable format. Reloading restores an ordinary
fitted model with that group's forecast origin. Wrap it in
`incremental_regression` again for subsequent staggered updates.
