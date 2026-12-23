# Simulate forecast paths

Use `forecast.paths` to ask how much demand two stores might see **in
total over the coming week**. Each draw adds one historical week's
forecast errors to the next week's point forecasts. Using the same week
for both stores retains the tendency for demand to surprise them together.

This example needs only the `forecast` extra. It creates two series that
share some daily variation and fits a weekly seasonal baseline.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(7)
dates = pd.date_range("2025-01-01", periods=98)
shared = rng.integers(-10, 11, len(dates)) + 20 * (dates.day_of_week >= 5)
sales = pd.DataFrame(
    {
        "unique_id": np.repeat(["north", "south"], len(dates)),
        "ds": dates.append(dates),
        "y": np.r_[80 + shared, 50 + shared + rng.integers(-4, 5, len(dates))],
    }
)
result = forecast.run(
    sales,
    {"weekly": forecast.seasonal(7)},
    horizon=7,
    windows=12,
    step=7,
    level=None,
)
draws = forecast.paths(result, model="weekly", num_samples=1000, seed=42)
totals = draws.groupby("sample")["prediction"].sum()
print(totals.quantile([0.05, 0.5, 0.95]))

daily = forecast.paths(
    result,
    model="weekly",
    num_samples=1000,
    seed=42,
    quantiles=(0.05, 0.5, 0.95),
)
print(daily[["unique_id", "ds", "quantile", "prediction"]].head(3))
```

The seeded run gives a median weekly total of 968 units, with the 5th
and 95th percentiles at 920 and 1,029 units.

Each `sample` identifies one possible week across both stores. Sum the
14 predictions within each sample before taking quantiles of the totals.
Adding daily quantiles would generally give a different answer. Use the
second call for marginal quantiles of each store and day. It summarizes
the same draws with linear interpolation.

## How sampling works

- Pick a model present in both `result.backtest` and `result.future`.
  Choosing `"auto"` uses the historical errors of the rolling selector,
  including its past changes of model.
- The method keeps a historical origin only if every requested series and
  lead has a forecast and an outcome released **strictly before** the
  future origin. It needs at least two such origins. A release exactly at
  the future origin disqualifies that historical vector.
- Each draw samples one eligible origin uniformly with replacement.
  At each matching series and lead, the simulated value is the future
  prediction plus historical actual minus historical prediction. Signed
  errors preserve historical bias. Simulated values can be negative.
- The output keeps `unique_id`, `ds`, `origin`, `model` and `horizon`.
  `n_origins` counts eligible vectors. Raw draws include a zero-based
  `sample` and its `source_origin`. Passing distinct `quantiles` in
  (0, 1) replaces those two fields with `quantile`.
- For staggered calendars, use `joint=False` to sample each series using
  its own forecast origin and release cutoff. This keeps dependence across
  leads within each series and discards dependence across series.

## Interpreting the spread

Here 1,000 draws reuse only 12 historical weeks. More draws reduce
simulation noise without adding historical scenarios. Overlapping windows
can share outcomes, so the number of independent observations may be
smaller still. Use representative history and check performance on held-out
dates, especially when the scale or variability of demand changes. These
empirical quantiles carry no coverage guarantee.
