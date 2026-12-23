# Compare daily and monthly forecasts

A planner needs a total for next month and a daily schedule that adds up to
it. Fit both models using the same cutoff. Each training table keeps its
own time scale, so a month can span 28, 29, 30 or 31 daily predictions.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = pd.date_range("2023-01-01", "2024-03-31")
sales = pd.DataFrame({
    "ds": days,
    "y": 12 + days.day_of_week + 3 * (days.day == 1),
})
monthly = forecast.aggregate_periods(sales, freq="D", target_freq="MS")
result = forecast.mixed_run(
    {"D": sales, "MS": monthly},
    {"last": forecast.seasonal(1), "season": forecast.seasonal(7)},
    anchor="MS", horizon=1, windows=8, level=0.8,
    reconcile="ols", bottom="D",
)

print(result.leaderboard[["freq", "model", "n", "mae", "miss_rate"]])
daily_run = result.at("D")
monthly_run = result.at("MS")
print(monthly_run.future[["model", "base_prediction", "prediction"]])
totals = daily_run.future.groupby("model")["prediction"].sum()
plan = monthly_run.future.set_index("model")["prediction"]
np.testing.assert_allclose(totals, plan.loc[totals.index])
print(forecast.date_scores(monthly_run.backtest).nlargest(3, "absolute_error"))
```

## Choose calendars and cutoffs

- Use period starts for `ds`. In this example `MS` is the first day of the
  month. A January total covers January 1 up to, but excluding, February 1.
  `aggregate_periods` requires whole periods and gives each total the latest
  `available_at` of its components. It drops features and unlabeled rows.
- Supply at least two regular panels with the same first future date.
  `horizon` and `step` use the anchor frequency. Every forecast span must
  start and end on a boundary of **each** supplied calendar.
- Each named forecaster receives its panel's `freq` and trains from scratch
  on observations published strictly before the common origin. A seven-step
  lag means seven days for one model fit and seven months for another.
  For different seasonalities by calendar, supply a callable that selects
  its period from `freq`. The optional `max_history` is also in native units.
- For future features pass, for example, `known={"D": ["promotion"]}`.
  Supply that table's values through the live horizon. The same strict
  `known_at` checks as [regular runs](../README.md) apply, including periods
  forecast to bridge publication delays.

## Choose how predictions agree

| `reconcile` | Fit and output |
| --- | --- |
| `"none"` | Independent forecasts with shared cutoffs. Panels may have unrelated IDs, start dates and units. Omit `bottom`. |
| `"bottom_up"` | Keep the finest predictions and replace every total with the sum of its components. |
| `"ols"` | Make the smallest total squared adjustment to all native forecasts under the sum constraints. |

For either sum method, pass the finest frequency as `bottom`. Use additive
quantities such as units shipped. Each coarser panel must have the same IDs
and full observed span, match the sums of the fine observations and respect
their release times. Use independent fits for rates and averages.

Reconciliation treats every series and named model separately at each
origin. It uses only native predictions and calendar boundaries. Ordinary
least squares gives equal weight to each prediction and can produce
negative values. `base_prediction` retains the original model output for
comparison. Each leaderboard uses final predictions in that calendar's
units. Use `result.at(freq)` before feeding rows to other scoring tools, as
the same ID and lead can occur on multiple calendars.

Intervals use past reconciled errors published before the origin, separately
for each frequency, model, series and native lead. They measure marginal
uncertainty. Adding daily lower or upper bounds will generally give a
different result from the monthly interval.
