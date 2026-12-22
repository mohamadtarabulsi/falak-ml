# Compare forecasts by inventory cost

A missing unit can cost more than a leftover unit. Use `inventory_scores` to
compare decisions on the same demand windows, then `inventory_plan` to turn
future forecasts into quantities. The example uses three currency units per
shortage and one per surplus.

```python
import pandas as pd

from falak_ml import forecast

demand = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=28),
        "y": [4, 3, 5, 5, 6, 7, 3] * 4,
    }
)
models = {"last": forecast.seasonal(1), "weekly": forecast.seasonal(7)}
history = forecast.backtest(demand, models, horizon=3, windows=3, level=None)
costs = dict(shortage_cost=3, surplus_cost=1)
scores = forecast.inventory_scores(
    history, baseline="last", as_of="2025-01-29", **costs
)
print(scores[["model", "windows", "cost", "fill_rate", "win_rate"]])
assert scores.set_index("model").loc["weekly", "cost"] == 0

future = forecast.predict(demand, {"weekly": models["weekly"]}, horizon=3)
orders = forecast.inventory_plan(future, **costs)
assert orders.quantity.tolist() == [4, 3, 5]
```

The repeating pattern makes the weekly rule exact in this example. To
understand differences by location or date, use `by=("unique_id", "origin")`
or either key on its own, such as `by=("unique_id",)`.

## Choose quantities from a distribution

A point forecast supplies the quantity directly. With a distribution, the
target quantile equals the shortage cost divided by the sum of the two
costs. Increasing the shortage cost raises this quantile. Include the
requested level in quantile forecasts. With samples the planner takes the
lowest empirical quantity that minimizes average cost, without interpolating
between draws.

```python
import pandas as pd

from falak_ml import forecast

tomorrow = pd.Timestamp("2025-02-10")
levels = pd.DataFrame(
    {
        "unique_id": "store-4",
        "model": "demand",
        "origin": tomorrow,
        "ds": tomorrow,
        "horizon": 1,
        "quantile": [0.25, 0.50, 0.75],
        "prediction": [10, 14, 19],
    }
)
plan = forecast.inventory_plan(levels, shortage_cost=3, surplus_cost=1)
assert plan.target_quantile.item() == 0.75
assert plan.quantity.item() == 19
```

Quantities are nonnegative and can be fractional. The decision covers demand
for one period from zero stock. Apply pack sizes, lead times, existing stock
and capacity constraints separately. Both costs must be positive. Each can be
a scalar or a mapping covering every series ID.

## Compare on fully published windows

Pass one historical frame per forecast format. For example,
`forecast.inventory_scores(points, quantiles, samples, baseline="last")`
compares three formats. Use distinct model names across frames. All models
must cover the same series, origins, consecutive leads starting at one,
target dates and release times. Series can have different schedules.
Historical rows require nonnegative `actual` and a timestamp `available_at`.
Use UTC timestamps without a timezone for frame columns.

When you set `as_of`, the entire window for a series and origin must have
been released strictly before that time. A delayed middle period holds back
the whole window, even when the last period is published. Pending outcomes
can be blank. All predictions are required. Use the same horizon lengths
when comparing typical cost across groups.

Each window has weight one by default. Set `series_weight` to a complete
mapping of nonnegative priorities to weight each window for its series.
Zero priority removes a series. Counts of windows and periods are unweighted.

| Column | Interpretation |
| --- | --- |
| `cost` | Mean total shortage and surplus cost per window, lower is better |
| `shortage`, `surplus` | Mean total unmet and leftover units per window |
| `fill_rate` | Share of total demand filled across periods |
| `stockout_rate` | Fraction of periods with unmet demand |
| `relative_cost` | Mean cost divided by the baseline's mean cost |
| `win_rate`, `tie_rate` | Windows with lower or equal cost, as a fraction |

The final three comparison columns require `baseline`. Zero total demand or
zero baseline cost gives an undefined ratio (`NaN`).

Four additional columns show what happens if excess stock or unmet demand
carries forward within a window. The balance starts at zero at each origin.
`cfe` is mean final cumulative demand minus quantities ordered. Positive
values indicate a backlog. `pis` is mean net stock summed over the window
in unit-periods, with a backlog counted as negative stock. `mean_on_hand`
and `mean_backlog` show each side separately per period. These diagnostics
have no effect on the independent order costs or service rates above.

See [weighted forecast scores](weighted-scores.md) to compare the predictive
distributions themselves.
