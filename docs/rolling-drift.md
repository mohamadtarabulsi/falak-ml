# Forecast a changing local trend

A team plans staffing five days ahead. Its case volume is rising, but the
daily increase has slowed. Compare a recent average with a straight trend
and a trend whose daily increase shrinks within each prediction block.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.rolling_drift import rolling_drift

day = np.arange(80)
cases = pd.DataFrame(
    {
        "unique_id": "inbox",
        "ds": pd.date_range("2025-01-01", periods=len(day)),
        "y": np.round(12 + 55 * (1 - np.exp(-day / 32)) + day % 7),
    }
)
cases["available_at"] = cases.ds + pd.Timedelta(2, "D")
models = {
    "average": forecast.aggregate_baseline(window=8, block=3),
    "trend": rolling_drift(window=8, block=3),
    "damped": rolling_drift(window=8, block=3, damping=0.75),
}
result = forecast.run(cases, models, horizon=5, windows=6, step=5)
print(result.leaderboard[["model", "mae"]])
print(result.future[["model", "ds", "prediction"]])
```

Falak starts with the last eight released targets per series. The change
between the first and last divided by seven is the estimated daily trend.
With a slope of four and damping of 0.75, the first three daily increases
are 3, 2.25 and 1.6875. At the next block, Falak slides the window forward
three days, includes its own forecasts, estimates a new slope and restarts
the damping. A damping of one preserves the slope within a block. A
damping of zero repeats the latest value.

The two unreleased days take up the first two steps, so this example
predicts seven steps and scores the last five. Both baselines use only
the targets. Drift needs a window of at least two released observations
and can forecast fractional or negative values.

## Choose when to update

Both `rolling_drift` and [`aggregate_baseline`](aggregate-baseline.md)
accept `align_end`. With seven steps and a block of three, the default
updates after steps three and six. Extending the horizon preserves the
earlier predictions. Set `align_end=True` to update after steps three
and four instead, leaving a full final block. Then changing the requested
horizon can change earlier predictions.

For comparison with [Darts global baselines](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/global_baseline_models.py),
use `align_end=True` to match the [final block schedule](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/pl_forecasting_module.py#L541-L581).
Use the input chunk length for `window` and output chunk length for `block`.

| Darts baseline | Falak settings |
| --- | --- |
| GlobalNaiveDrift | `rolling_drift(window, block=block, align_end=True)` |
| GlobalNaiveAggregate with mean | `forecast.aggregate_baseline(window, block=block, align_end=True)` |
| GlobalNaiveSeasonal | `forecast.aggregate_baseline(window, reducer=lambda row: row[0], block=block, align_end=True)` |

A numerical comparison against Darts 0.48.1 used two 31-step series,
four window and block pairs and five horizons per model. Across these
60 forecasts the largest absolute difference was below `3e-15`.
