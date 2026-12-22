# Forecast sales within capacity

A store with 60 seats cannot sell 71 seats. Capping its forecast in isolation
can leave the chain forecast above the sum of its stores. Use
`reconcile_bounded` to adjust store and chain forecasts together, then compare
the errors from the adjusted backtest with the original ones.

## Replay each limit at the time it was known

From the repository root, train a model on both stores and the chain total.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

sales = pd.read_csv("examples/daily.csv")
totals = sales.groupby("ds", as_index=False)["y"].sum().assign(unique_id="all")
result = forecast.run(
    pd.concat([sales, totals], ignore_index=True),
    {"ridge": forecast.model("ridge")},
    horizon=2,
    windows=10,
    direction=True,
    ensemble=False,
    select=False,
)
groups = {"all": ["east", "west"]}
```

Suppose the chain can serve 190 customers a day. The East store announces
a limit of 60 for April 7 at noon the day before. An update to 40 arrives
at midnight, too late for the April 7 forecast issued at midnight.

```python
bounds = {"all": (None, 190)}
schedule = pd.DataFrame(
    {
        "unique_id": ["east", "east"],
        "ds": ["2025-04-07", "2025-04-07"],
        "known_at": ["2025-04-06T12:00Z", "2025-04-07T00:00Z"],
        "upper": [60, 40],
    }
)
plan = forecast.reconcile_bounded(
    result, groups, bounds=bounds, schedule=schedule
)
print(plan.future[["unique_id", "ds", "base_prediction", "prediction", "at_upper"]])
print(result.leaderboard[["model", "mae"]])
print(plan.leaderboard[["model", "mae"]])

first = plan.future.query("horizon == 1").set_index("unique_id")
assert first.at["east", "bound_upper"] == 60
assert first.at["east", "prediction"] == 60
np.testing.assert_allclose(
    first.at["all", "prediction"],
    first.at["east", "prediction"] + first.at["west", "prediction"],
)
```

- `bounds` applies to every origin. Only use limits already known before
  the first backtest. Each pair gives a floor and ceiling. Use `None` for
  an open side or equal endpoints to hold a total fixed.
- `schedule` supplies limits for individual target dates. Include `lower`,
  `upper` or both. The latest row per series and date with `known_at < origin`
  replaces earlier scheduled limits. A blank endpoint removes that side of the
  scheduled restriction. Timestamps use UTC. Duplicate revisions are rejected.
- The effective range intersects both kinds of limits and a default floor of
  zero. Set `nonnegative=False` for signed quantities such as net flows.
  Impossible constraints raise an error.
- Both `backtest` and `future` record `base_prediction`, signed `adjustment`,
  `bound_lower`, `bound_upper`, `at_lower` and `at_upper`. An absent bound
  appears as NaN. Observed outcomes remain unchanged. The leaderboard scores
  the adjusted predictions. Marginal intervals use released errors from
  those forecasts and can extend beyond a bound.

## Simulate feasible demand

For a staffing decision, constrain every joint draw, then count how often
East reaches its limit. Start with draws from the original run.

```python
draws = forecast.paths(result, model="ridge", num_samples=100, joint=True)
feasible = forecast.reconcile_bounded_samples(
    draws, groups, bounds=bounds, schedule=schedule
)
day = feasible.query("horizon == 1").pivot(
    index="sample", columns="unique_id", values="prediction"
)
np.testing.assert_allclose(day["all"], day["east"] + day["west"])
assert day["all"].max() <= 190 and day["east"].max() <= 60
print("Share of draws at the East limit", day["east"].eq(60).mean())
```

This share describes the adjusted scenarios. The projection can put many
draws exactly on a bound. Check forecast calibration on held-out dates.
Each joint draw adds up, while marginal quantiles generally do not.

## How the adjustment works

Supply predictions for every node, including totals. Nested groups and
overlapping totals are allowed. As in [ordinary reconciliation](reconciliation.md),
the solver minimizes the sum of squared changes to all predictions subject to
the hierarchy, here with the additional limits. Pass `variances` with one
positive forecast error variance per series to weight each squared change
by its inverse variance. Use estimates from before the backtest. Larger
variances allow larger adjustments.

The solver works on continuous values independently for each model, origin,
target date and draw. It uses a QR factorization of the weighted summing
matrix and an active set of binding limits. Integer allocations and budgets
spanning several dates require a separate decision step. If you only have
leaf forecasts, [aggregate](hierarchy.md) them first.
