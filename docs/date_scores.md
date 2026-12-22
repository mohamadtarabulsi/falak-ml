# Find the dates behind a score

Use `date_scores` on historical rows to see which forecasts contributed to
a model's average loss. The same target date can appear at several leads.
Keep `origin` and `horizon` when comparing those forecasts.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

sales = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=60),
    "y": np.arange(60) % 7 + 8,
})
sales.loc[56, "y"] = 38
history = forecast.backtest(
    sales, {"weekly": forecast.seasonal(7)},
    horizon=3, windows=12, step=1,
)
rows = forecast.date_scores(history, direction=True)
columns = ["origin", "ds", "horizon", "actual", "prediction",
           "absolute_error", "direction_miss"]
print(rows.nlargest(5, "absolute_error")[columns])
assert rows["absolute_error"].mean() == forecast.scores(history)["mae"].iloc[0]

samples = forecast.probabilistic(
    sales, {"samples": forecast.npts_samples(num_samples=50)},
    horizon=3, windows=4, step=1,
)
losses = forecast.date_scores(samples, direction=True)
print(losses[["origin", "ds", "crps", "brier", "p_up", "actual_direction"]])
```

| Forecast input | Columns to inspect |
| --- | --- |
| Points | `error` equals prediction minus actual. `absolute_error`, `squared_error` and `smape` measure magnitude. |
| Points with bounds | `covered` uses both endpoints inclusively. `width` and `covered` are missing until the bounds are available. |
| Quantiles | Each level gets `pinball` loss and `coverage`, true when the actual is at or below that quantile. |
| Samples | One row per distribution with empirical `crps`, `p_down`, `p_flat`, `p_up` and three-class `brier` loss. |

`direction=True` compares outcomes to the last published value at the
origin. Points and individual quantiles also get `predicted_direction` and
`direction_miss`. For a model's central direction, use its median quantile.
Sample probabilities split the mass between down, flat and up without
breaking ties. A mistimed release can change which reference is available.

When replaying a decision at a cutoff, filter these rows to
`available_at < cutoff` before choosing a model. A published outcome may
arrive long after its target date.
