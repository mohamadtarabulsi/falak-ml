# Update a trained network as new data arrives

Use `fitted.predict` to refresh the input context with the latest observations.
Use `fitted.fine_tune` when those observations should also change the weights.
Each update starts with a copy of the learned parameters and a fresh optimizer.
You can keep using the previous model and compare both on a later holdout.

## Add a store with a shorter sales history

This runnable example uses the [neural installation](neural.md) and daily sales
from two stores. The first fit ends on January 14. The next training panel
includes a third store that opened on January 10. Reporting for store B ends
two days earlier than for A and C.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast


def store(name, region, start, end):
    dates = pd.date_range(start, end)
    day = np.arange(len(dates))
    return pd.DataFrame({
        "unique_id": name,
        "ds": dates,
        "y": 20 + day + day % 7,
        "available_at": dates + np.timedelta64(18, "h"),
        "visits": 150 + day,
        "region": region,
        "promo": day % 5 == 0,
        "known_at": "2025-12-20",
    })


history = pd.concat([
    store("A", "east", "2026-01-01", "2026-01-21"),
    store("B", "west", "2026-01-03", "2026-01-19"),
    store("C", "west", "2026-01-10", "2026-01-21"),
], ignore_index=True)
history["promo"] = history["promo"].astype(int)
first = history[(history.ds <= "2026-01-14") & (history.unique_id != "C")]
recipe = forecast.neural("gru", context=5, block_size=2, epochs=4)
parent = recipe.fit(
    first, known=["promo"], past=["visits"], categorical=["region"]
)
parent.save("sales-jan14.npz")

previous = forecast.load_neural("sales-jan14.npz")
updated = previous.fine_tune(
    history, new_only=True, epochs=2, learning_rate=0.001
)
updated.save("sales-jan21.npz")

future = updated.future_frame(history, horizon=2).assign(
    promo=0, known_at="2026-01-18"
)
print(updated.predict(history, horizon=2, future=future))
```

All three stores get predictions for January 22 and 23. The future frame
also requests promotions for B on January 20 and 21 so the model can
forecast across its reporting gap. Supply only values known before the
forecast origin.

## Choose which observations to learn from

- With the default `new_only=False`, the optimizer can learn from every
  eligible training window you supply. This is useful when transferring
  to another group of series or replaying older examples alongside new ones.
- With `new_only=True`, only targets whose `available_at` strictly exceeds
  the previous global cutoff contribute to the loss. In the example the
  cutoff is January 14 at 18:00 UTC. Earlier sales still provide context,
  including for C. A late release can qualify even when its observation
  date is older. The cutoff is shared across IDs, so a newly added store
  does not automatically get all of its history scored.
- Pass `sample_weight="cost"` to weight eligible observations by a [weight
  column](neural-weights.md) on the update panel. Specify the column again
  for each update. At least one eligible training target needs positive
  weight.

Supply enough consecutive data for each series to form a complete window
of `context + block_size` observations. `fine_tune` leaves out a shorter
series and names it in a warning. The saved model contains learned
weights and a feature schema. Supply historical context on each call.
Target scaling is recomputed from each window's own context. Numeric side
inputs keep the level and spread measured in the first fit, so the learned
weights keep their meaning. A column that had never changed before is
measured on the update. The original frequency, feature order, categorical
levels and output distribution carry over. A new ID can reuse a fitted
region. To learn new category levels, fit a fresh recipe with the expanded
vocabulary.

Each update records its own diagnostics in `updated.training`. Validation
is off by default. To select an epoch, provide histories ending on a common
date and use `validation_windows` and optionally `patience`. All validation
origins must follow the previous cutoff. The updated cutoff includes the
latest release used for validation and never decreases. Keep a later,
separate period for testing.

For an interrupted fit with unchanged training data, [resume the optimizer
from a training checkpoint](neural.md#resume-an-interrupted-fit).
