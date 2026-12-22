# Compare saved forecasts on a fresh time period

A model can lead on validation and fall behind when demand changes.
`forecast.predictor_leaderboard` compares every fitted candidate and the
ensemble on the same later dates. `forecast.replay_predictor` gives you
each individual forecast so you can find which series or lead changed.

Run `python -m pip install "falak-ml[forecast]"`. This example trains two
models, reloads the saved [predictor](predictor.md) and measures error over
three new weeks.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(120)
data = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=len(days)),
        "y": 40 + days / 10 + 8 * np.sin(2 * np.pi * days / 7),
    }
)
train, fresh = data.iloc[:-21], data.iloc[-21:]
models = {
    "recent": forecast.regression(lags=(1, 2)),
    "weekly": forecast.regression(lags=(1, 7), strategy="direct"),
}
base = forecast.Predictor(7, metric="mae").fit(train, models, windows=3)
with TemporaryDirectory() as directory:
    path = Path(directory) / "weekly.fv"
    base.save(path)
    predictor = forecast.Predictor.load(path)

report = forecast.predictor_leaderboard(predictor, fresh, extra_info=True)
print(report[["model", "weight", "validation_mae", "test_mae"]])
assert (report.test_n == 21).all()

rows = forecast.replay_predictor(predictor, fresh, models="ensemble")
print(forecast.scores(rows, by=["horizon"]))
assert rows.origin.nunique() == 3
assert predictor.origin == fresh.ds.min()
```

The first week starts from the original fitted state. For week two,
each candidate uses week one's released observations to update its lags.
The model parameters and ensemble votes remain fixed across all three weeks.
The replay operates on copies, leaving the saved state and live predictor
unchanged. To advance the live predictor, use `predictor.update(fresh)`.
To relearn the ensemble weights, see [refresh](predictor-refresh.md).

## Match the schedule you use in production

Supply observed targets starting at `predictor.origin`, one row per date
for every fitted series. Include any declared features and release times.
Use the same frequency and series IDs as training. A CSV or Parquet file
works in place of the DataFrame.

- The default schedule ends on the last date and steps back one full
  horizon at a time. Any leftover dates at the start update the history.
- Use `windows=4, step=1` for the last four daily origins on a daily series.
  Each origin and lead counts separately, even when target dates overlap.
- Use `cutoffs=[predictor.origin, fresh.ds.iloc[10]]` for two specific
  origins. Each cutoff is the first forecast date. A table of
  `unique_id, origin` pairs is also accepted when all IDs share the same
  cutoffs. Every requested origin needs a full horizon of observations.
- Specify `models=["weekly", "ensemble"]` to compare a subset. Ensemble votes
  stay as fitted, including votes from members omitted from the report.

Before each forecast, all dates through the preceding period must have
observed targets with `available_at` strictly earlier than that origin.
The default release is one nanosecond before the next period. If a delayed
release blocks a required lag update, the replay raises an error.
Each active future covariate requires `known_at` strictly before its forecast
origin. Targets from the forecast horizon enter the result as outcomes only.
The report scores those outcomes retrospectively, including labels released
after the final forecast.

## Read the leaderboard

Omit `fresh` to inspect the original validation metrics alone. With fresh
data, the leaderboard sorts by the fitted objective on the test period.
The original lead weights apply to both periods. A lead with weight zero
does not contribute to the counts or averages. Functions in `extra_metrics`
still receive it, so they can add up errors over a window.

Use `sort_by="mae"` to order by smallest absolute error in the target units
or `sort_by="direction_accuracy"` for the largest fraction of correctly
predicted changes from the last observed target. The report also supports
`rmse`, `smape`, `wape` and `miss_rate`. With `extra_info=True` it includes
the estimator, strategy, ensemble weight and timings from the original fit,
and `test_seconds`, the time that each model took to forecast `fresh`.
The ensemble needs the sum of its members. Compare `test_seconds` before you
choose a [local model](predictor-local.md) such as ETS: it fits every series
again at each forecast, so its `refit_seconds` is close to zero.
If you choose a new model using this comparison, reserve another later
period to measure how well that choice generalizes.

A model trained with [`fit_single`](predictor.md#fit-a-model-you-have-already-chosen)
competed with no other, so it has no validation scores. With `fresh` the
table shows its test scores.

## Compare the cost of mistakes

For an inventory forecast, an unmet order might cost five times as much
as a surplus unit. Add that cost to both periods and rank models by it.

```python
def inventory_cost(rows):
    shortage = rows.actual - rows.prediction
    return 5 * shortage.clip(lower=0) + (-shortage).clip(lower=0)


costs = forecast.predictor_leaderboard(
    predictor,
    fresh,
    extra_metrics={"cost": inventory_cost},
    sort_by="cost",
)
print(costs[["model", "validation_cost", "test_cost"]])
assert costs.test_cost.is_monotonic_increasing
```

Each function gets an independent frame for one model and period. Return
one finite value per row in the same order. A pandas Series must preserve
the input index. Booleans give a weighted fraction of successful rows.
Use `ascending=False` with `sort_by` to put high scores first. The example
costs are weighted averages per forecast. Overlapping windows count each
forecast separately, even when they concern the same target. These extra
metrics leave the fitted objective and votes unchanged.
