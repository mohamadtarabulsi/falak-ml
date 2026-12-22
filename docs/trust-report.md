# Check whether to trust a forecast

A good score can come from a leak, from luck or from a period that won't
return. `trust_report` runs the checks for that on a trained `Predictor` and
gives each one a pass, a fail or not checked, with the next step.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(3)
day = np.arange(240)
sales = pd.concat(
    pd.DataFrame(
        {
            "unique_id": store,
            "ds": pd.date_range("2025-01-01", periods=240),
            "y": 50 + 10 * np.sin(2 * np.pi * day / 7) + rng.normal(0, 3, 240),
        }
    )
    for store in ("north", "south", "east")
)
cutoff = pd.Timestamp("2025-08-22")
train, test = sales[sales["ds"] < cutoff], sales[sales["ds"] >= cutoff]

predictor = forecast.Predictor(horizon=7)
predictor.fit(train, windows=8, calibration_windows=4)
report = predictor.trust_report(test)
print(report)
```

```text
Trust report: 6 passed, 1 not checked

PASS         Inputs were known in time: The model uses no inputs besides the target.
PASS         Beats repeating the last value: Its mae is 71% lower over 12 forecast dates.
PASS         Beats repeating last week: Its mae is 20% lower over 12 forecast dates.
NOT CHECKED  80% ranges hold: 4 calibration dates are too few to count misses.
             Next: Call fit with calibration_windows=6 or more.
PASS         Can't predict shuffled answers: Retrained on random answers, it does no better than luck.
PASS         Same answer with another random seed: New seeds move forecasts by 3% of the usual error.
PASS         Holds up on untouched data: Its mean error is 2.697, against 2.47 in a typical past window.
```

`report.passed` is true when nothing failed, `report.failures` names the
failed checks and `report.table` holds every line as a frame.

## What each line checks

- **Inputs were known in time.** Repeats the
  [input check](input-leaks.md) that runs in every fit.
- **Beats repeating the last value, or last week.** For monthly rows it is last
  year. Compares past forecasts with both guesses on the same dates. The test is
  the one from [Check that a model beats no change](no-change.md). It needs
  eight dates. A gain above 5% that could still be luck counts as not checked.
- **80% ranges hold.** Rebuilds the range of each calibration date from the
  errors of earlier dates and counts how often it held the outcome.
- **Can't predict shuffled answers.** Puts the targets of each series in a random
  order and trains again. Nothing can predict them, so a model that does is
  reading the answers.
- **Same answer with another random seed.** Trains with three new seeds. It
  fails when they move the forecast by more than half of the usual error.
- **Holds up on untouched data.** Scores the next horizon, which you pass as
  `test`. It fails when the error is larger than past windows can explain.

Use untouched data once, at the very end. A set that you check after every
change becomes part of the training.

Training again takes about as long as two fits. Pass `retrain=False` to skip
those two checks. Nothing here counts as a new trial in a
[trial log](trial-log.md).

A pass means that the check found no problem. It can't show that the future will
look like the past.
