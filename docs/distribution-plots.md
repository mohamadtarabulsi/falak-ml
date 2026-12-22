# Inspect observed and simulated demand

Run `python -m pip install "falak-ml[diagnostics]"` for plotting. Each call
returns a Matplotlib figure with one histogram per selected component.

## Will three days of demand exceed stock?

Run this example from the repository root. First add the demand within
each simulated path. Then inspect the totals on the last forecast date.

```python
from falak_ml import forecast

draws = forecast.probabilistic(
    "examples/daily.csv",
    {"forest": forecast.forest_samples(samples=128, seed=42)},
    horizon=3,
)
paths = forecast.Components.from_samples(draws)
totals = paths.cumsum()
fig = forecast.plot_distribution(
    totals, date=totals.dates[-1], threshold=218, bins=12
)
for axis in fig.axes:
    print(axis.get_title(loc="left"))
```

The percentage on each panel is the fraction of paths strictly above
218 units. The dashed line marks the threshold if it falls inside the
observed range. The [forest sampler](forest-distribution.md) simulates
each location separately. Its paths do not capture shared shocks across
locations. Select one model and forecast origin before converting a
backtest to `Components`.

## Compare observations available at a cutoff

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

observations = forecast.Components(
    np.array([2, 3, 9]),
    dates=pd.date_range("2025-01-01", periods=3),
    available_at=pd.date_range("2025-01-02", periods=3),
)
fig = forecast.plot_distribution(
    observations, as_of="2025-01-04", bins=2, threshold=2
)
assert "50.0% above 2" in fig.axes[0].get_title(loc="left")
```

The last observation was published at the cutoff. Only 2 and 3 were
available strictly before it. With `as_of`, supply explicit release
times. A date counts only if every selected component was published
before the cutoff. Use `components=["west", "east"]` to set the subset
and display order. Timestamps are compared in UTC.

Omit `date` to pool the selected dates. Each time and sample pair has
equal weight, even on an irregular calendar. Choose 1 to 1,000 bins
per component or use the default of 20. With `density=True`, each
histogram has unit area. This leaves the exceedance rate unchanged.
