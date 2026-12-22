# Evaluate a blend on unseen windows

Use a tuple for `windows` in [Predictor](predictor.md) to separate learning the
blend from measuring its error. In this example the first two forecast
origins train a blend. The next two let a second blend choose among the
same models and the first blend. The last origin measures the second
blend's error with its weights frozen. Two later origins are reserved for
interval calibration.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(120)
history = pd.DataFrame(
    {
        "ds": pd.date_range("2024-01-01", periods=len(days)),
        "y": 10 + 0.1 * days + 2 * np.sin(2 * np.pi * days / 7),
    }
)
fitted = forecast.Predictor(horizon=2, freq="D").fit(
    history,
    windows=(2, 2, 1),
    calibration_windows=2,
)
print(fitted.ensemble_stages())
print(fitted.weights)
print(fitted.leaderboard())
print(fitted.predict())
assert fitted.validation_predictions().origin.nunique() == 1
assert fitted.calibration_predictions().origin.nunique() == 2
```

## Interpret the evidence

- `windows=(3, 2)` uses three origins for learning and two for evaluation.
  Add intermediate counts to learn additional layers. A single integer
  keeps the usual workflow, where learning and reporting share validation
  rows.
- Each selection layer uses greedy voting on its own block. Earlier blends
  enter as additional candidates. `ensemble_stages()` records original
  model votes, votes for earlier blends in order, and the equivalent
  integer counts over original models. The last counts determine
  `weights`. A later layer may ignore an earlier blend.
- The leaderboard and `validation_predictions()` cover only the final
  evaluation block. Treat the score for the frozen ensemble as the
  estimate for the chosen procedure. Picking a new winner after reading
  the table needs another independent test.
- Calibration receives a separate, later block. For real work, reserve
  enough origins to estimate the requested tails. Deployment retrains
  members on the full history. The leaderboard measures forecasts
  generated before those outcomes were available.

## Choose origins

Each count is a positive number of forecast origins. By default the
spacing matches the forecast horizon. A shorter `step` can overlap target
dates within a layer, so rows may share outcomes. Between layers the
planner leaves room for the whole horizon and any extra publication delay.
All outcomes used to learn a layer must be released before the first
origin in the next layer. Reserve extra history when release times vary.
The planner raises an error if there are too few dates.

Keep the same candidates throughout. Tuple windows require strict error
handling and a fixed list of candidates. Omit `time_limit`, `patience`,
`tuning_data` and explicit `cutoffs`. The usual `validation_refit` schedule
still applies across the planned origins. Saving and reloading preserves
the layer summaries. Compacting to fewer members drops the summaries
when they describe models omitted from the archive.
