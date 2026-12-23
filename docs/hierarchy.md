# Forecast a total from its parts

Stores need local forecasts for staffing. A distribution center needs the
sum across the stores it supplies. With bottom-up forecasting, those point
predictions agree by construction. Fit the store models once, then use
`forecast.aggregate` to evaluate each total on the same historical dates.

## From stores to a region and a chain

This example uses three stores with daily sales in units. Replace the
DataFrame with a CSV path containing `unique_id`, `ds` and `y` to use your
own series. Every store must share the same calendar.

```python
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=42)
stores = {"harbor": 45, "park": 30, "campus": 20}
sales = pd.DataFrame(
    [
        (store, date, base + date.day_of_week + date.day // 7)
        for store, base in stores.items()
        for date in dates
    ],
    columns=["unique_id", "ds", "y"],
)
local = forecast.run(
    sales,
    models={"last": forecast.seasonal(1), "week": forecast.seasonal(7)},
    horizon=2,
    windows=14,
    step=1,
    direction=True,
)
totals = forecast.aggregate(
    local,
    {"north": ["harbor", "park"], "chain": list(stores)},
    level=0.9,
)
live = totals.future.query("model == 'auto'")
print(live[["unique_id", "ds", "prediction", "lower", "upper"]])
print(totals.leaderboard[["model", "mae", "direction_accuracy"]])
print(forecast.scores(totals.backtest, by=("unique_id",)))
```

Use distinct series IDs within each group. Cross-group overlap is allowed.
Here, harbor and park each contribute once to north and once to the whole
chain. Define every group directly from the original series so a subgroup
cannot be counted twice. Use the string IDs from `local.future` even when
the input IDs are numbers. Give each total a new name.

## Reading the results

- `totals.future` and `totals.backtest` contain only group rows. Each
  prediction sums one model's forecasts for a common origin, target and
  horizon. The `auto` total sums the individual stores' choices. Its
  `selected_model` is blank when those choices differ. Inspect `local`
  to see each choice and the training dates.
- `totals.leaderboard` scores every requested total together. A store in two
  groups affects both scores. Compare models separately by group with
  `forecast.scores` as above.
- With `direction=True`, each group's `reference` sums the last sales
  figures available to the models at the origin. The leaderboard scores
  whether the forecast got the direction of the total change right. For
  example, if harbor gains four sales and park loses one, north is up
  three. A forecast of one fewer sale at harbor and four more at park
  gets both stores' directions wrong and north's direction right.
- A total's actual becomes available when the last member reports. Its error
  can calibrate only forecasts issued strictly after that time. For example,
  a release at 09:00 cannot affect a 09:00 forecast. Set `available_at` per
  observation in the input when reporting is delayed.
- The interval radius comes from past absolute errors of that group, model
  and horizon. Errors across stores may cancel or move together, so adding
  store bounds would give a different interval. At 90% coverage, bounds stay
  blank until nine eligible errors have arrived. `n_calibration` shows the
  count. Set `calibration_window` to limit recent errors or `level=None` to
  skip intervals.

Sum quantities in a common unit. For an average selling price, forecast
revenue and units separately and divide their totals where units are positive.

If you also model the totals directly, use [reconciliation](reconciliation.md) to adjust forecasts at all levels.
