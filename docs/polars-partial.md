# Update Polars series as observations arrive

A retailer receives two daily sales reports from one shop before another
shop sends its first report. Wrap a [fitted Polars model](polars-run.md)
with `incremental_polars` to keep each shop's calendar current without
retraining. The original fit stays synchronized. Both objects share its
estimators.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from falak_ml import forecast


def sales(start, stop, shops=("east", "west")):
    return pl.DataFrame(
        [
            {
                "unique_id": shop,
                "ds": day,
                "y": float(20 + day % 7 + 3 * (shop == "east")),
                "available_at": day,
            }
            for shop in shops
            for day in range(start, stop)
        ]
    )


model = forecast.fit_polars(
    sales(0, 60), freq=1, horizon=3, lags=(1, 7), keep_last_n=7
)
shops = forecast.incremental_polars(model)
shops.update(sales(60, 62, ["east"]))
assert shops.origins.rows() == [("east", 62), ("west", 60)]
assert shops.predict(ids=["east"])["ds"].to_list() == [62, 63, 64]
assert shops.predict(ids=["west"])["ds"].to_list() == [60, 61, 62]

with TemporaryDirectory() as folder:
    path = Path(folder) / "shops.falak"
    shops.save(path)
    restored = forecast.IncrementalPolars.load(path)

restored.update(sales(60, 62, ["west"]))
expected = model.update(sales(60, 62)).predict()
actual = restored.snapshot().predict()
np.testing.assert_allclose(actual["prediction"], expected["prediction"])
```

## Calendars and release times

- `origins` contains the first unobserved tick for each ID. Read `origin`
  alongside `ds` in a forecast. The same target date can represent a
  different lead for another shop.
- Each ID in `update` must start at its own origin and advance without
  gaps or duplicates. An error leaves the whole batch unchanged. Include
  the usual past, static and grouping columns. Set `available_at` when a
  release differs from the observation time. An observation can feed a
  lag only when its release precedes the relevant forecast origin.
- For [known inputs](polars-known.md), build the exact keys with
  `shops.make_future_dataframe(ids=["east"])`. Join the future values
  and their `known_at`, then pass the table to `shops.predict(future,
  ids=["east"])`. Check missing keys with `shops.get_missing_future(future,
  ids=["east"])`. Each input used by a model must be public before that
  shop's origin. Resupply future inputs after an update or a batch merge.
- `snapshot(ids)` gives an independently updatable `PolarsFitted` when
  all selected series have the same origin. Model callbacks during
  prediction run separately for each origin.

## Linked shops and new IDs

A shared regression does not require synchronized arrivals. A lag built
from a regional sales total does. Advance and select every shop in a
pooled lag group together. Global lags require the entire panel.

Call `shops.add(history)` with full histories for new IDs at a common
origin on the fitted calendar, no earlier than the oldest active origin.
When using pooled lags, supply new groups to keep existing totals intact.
Global lags prevent adding IDs this way. No estimator is retrained.

Archives store one copy of the supported numeric estimators and retain each
calendar, observation history, release time and scale state. Training fitted
values stay on the original model. Use [limited retention](polars-retention.md)
to bound the stored history where the lag and transform settings permit it.
The file is unencrypted and should be protected like the input data.
