# Compare a selective refit with the original predictor

`Predictor.fit` already retrains completed recipes on all released training
rows after rolling validation. A selective refit is useful after appending
observations with `update`, or after transferring a fitted predictor to new
series. Keep the original object to compare forecasts at the same origin.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

t = np.arange(90)
panel = pd.DataFrame({
    "ds": pd.date_range("2024-01-01", periods=len(t)),
    "y": np.sin(t / 3) + 0.1 * t,
})
base = forecast.Predictor(2, metric="mae").fit(
    panel.iloc[:80],
    models={
        "ridge": forecast.regression(lags=(1, 7)),
        "last": forecast.model("naive"),
    },
    windows=3,
)
base.update(panel.iloc[80:])
candidate = forecast.refit_predictor(base, models="ridge")
print(base.predict(model="ridge"))
print(candidate.predict(model="ridge_FULL"))
print(candidate.model_best, candidate.weights)
```

## Which models change?

- Omit `models` to refresh all candidates. Pass a name or a sequence to pick
  specific candidates. The special name `"ensemble"` refreshes its voters.
- The returned predictor replaces each selected candidate under its old
  name plus `suffix` (default `"_FULL"`). Existing names are reserved.
  Other candidates remain available with unchanged fits. In particular,
  leaving out a validation winner retains its forecasts and votes.
- `is_fit` is true after fitting or loading. `model_best` reads the first
  row of the current validation leaderboard, including the ensemble. Tied
  rows can change order after renaming. For `fit_single` the sole candidate
  is returned. The default forecast still uses the ensemble.
- With [`min_history`](short-items.md), a series that has reached the limit
  since the last training joins it only if you refresh every candidate. All
  candidates must follow the same series, so it stays in `short_series` when
  you pick some of them.

The returned predictor can be saved and updated independently. To retrain
all candidates in place without renaming, use `base.refit_full()`.

## What evidence is retained?

Votes, fit timings, stages, validation scores and calibration errors still
describe the original run, with model names remapped. A refit does not
rerun selection or measure gains on fresh observations. Evaluate both
predictors on the same later outcomes to compare them.

After `transfer`, trainable recipes fit on the active target panel alone.
Unselected candidates retain their transferred source parameters. Fixed
pretrained projections and frozen checkpoints use the current context
without changing their weights. Source validation still describes the
source panel. Reusing source calibration remains opt-in at transfer, and
its coverage may change after a domain shift or a refit.
