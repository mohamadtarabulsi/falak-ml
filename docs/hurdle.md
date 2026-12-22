# Forecast promotions and intermittent demand

A promotion can change the chance of selling anything and the number of units
sold on days with sales. A hurdle model fits these effects separately. Use
`hurdle_model()` for expected units, `hurdle_quantiles()` for daily risk and
`hurdle_samples()` for plans that depend on several consecutive days.

## Compare ordinary and promotional days

This example generates daily unit sales, schedules one promotion in the next
two days and evaluates the model on earlier rolling windows. To use your own
data, replace the example frame with a CSV containing the same five columns.
Parse `ds` and `known_at` as dates. Keep future `y` blank. Record zero only for
periods with observed zero sales.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.hurdle import (
    hurdle_model, hurdle_quantiles, hurdle_samples,
)

rng = np.random.default_rng(29)
dates = pd.date_range("2024-01-01", periods=182)
promo = (rng.random(len(dates)) < 0.3).astype(int)
promo[-2:] = [0, 1]
sold = rng.random(len(dates)) < 0.04 + 0.6 * promo
units = np.where(sold, 1 + rng.poisson(2 + 3 * promo), 0)
sales = pd.DataFrame({
    "unique_id": "part",
    "ds": dates,
    "y": units,
    "promo": promo,
    "known_at": dates - pd.Timedelta(days=14),
})
sales.loc[180:, "y"] = np.nan

plan = dict(horizon=2, known=("promo",))
points = forecast.run(
    sales, {"demand": hurdle_model()}, windows=12, step=2,
    ensemble=False, select=False, level=None, **plan,
)
print(points.future[["ds", "prediction"]])
marginal = forecast.probabilistic(
    sales, {"demand": hurdle_quantiles()}, **plan,
)
print(marginal[["ds", "quantile", "prediction"]])
```

In this example the mean forecast is about 0.06 units for June 29 and 4.31
for the June 30 promotion. The daily medians are 0 and 5. Even the 90th
percentile is zero on the first day because a sale is unlikely.

## Plan inventory over the two days together

Simulate whole paths. Each day's draw updates that path's lagged demand.
Sum within each path before taking the order quantile. Adding daily
quantiles can misrepresent the risk of running out over the full lead time.

```python
models = {"demand": hurdle_samples(samples=500, seed=7)}
history = forecast.probabilistic(
    sales, models, windows=30, step=2, **plan,
)
totals = forecast.lead_time_totals(history)
print(forecast.distribution_scores(totals))
print(forecast.inventory_scores(totals, shortage_cost=4, surplus_cost=1))

orders = forecast.lead_time_orders(history, calibration=history, level=0.8)
print(orders["covered"].value_counts(dropna=False))
print(orders[["covered", "shortage", "surplus"]].mean())

future = forecast.probabilistic(sales, models, **plan)
order = forecast.lead_time_orders(future, calibration=history, level=0.8)
print(order[["model", "base_quantity", "n_calibration", "quantity"]])
```

The example uses 30 nonoverlapping historical windows. For each decision,
`lead_time_orders` adjusts the empirical order with errors from previously
released totals. The first four windows have too few earlier errors for
an 80% order and show missing coverage. The order covered demand in 22 of
the remaining 26 windows. The final two-day order is 8 units. Check coverage
and surplus on your own history, especially when a promotion policy changes.

## Fitting and timing

- Supply a complete regular panel with nonnegative integer targets. Use
  `available_at` for target publication times and `known_at` for planned
  features. Features must be published before the relevant issue time.
  `run` and `probabilistic` apply these cutoffs. Calling the forecaster
  directly on plain frames assumes all supplied inputs are available.
- Each fit pools eligible observations across IDs. An item with a history
  of zeros can borrow information from other items. If every eligible
  target is zero the forecast is exactly zero. An entirely new ID needs
  history before it can supply lags. Avoid inventing zeros before launch.
- The standard regression options `lags`, `windows`, `ewm`, `calendar`
  and `transforms` apply to both parts. Keep target scaling off. Both
  estimators can also use the runner's `past`, `static` and `categorical`
  features. Past values stay fixed at the last release during simulation.
- Point forecasts and daily quantiles fit each lead separately, including
  any delay between the last observation and forecast origin. Allow at
  least the feature window width plus the longest lead per ID. Simulation
  fits one step and reuses it. Its longer-term marginals may differ from
  the direct forecasts. Each series receives independent random draws.
  Set `seed` for the sampler and seed custom estimators separately.

## Customize the distribution

The default classifier is logistic regression. The default size regressor
is Poisson regression. Each standardizes its own input features. Pass a
cloneable scikit-learn classifier with `predict_proba` as `occurrence` and a
regressor predicting a nonnegative mean as `size`. The classifier learns
whether demand is positive. On positive rows only, the size regressor
learns units **beyond the first**, so its response is `y - 1`. A single
occurrence class gives its exact observed probability. Sales of one unit
only give zero excess.

For sale probability `p` and conditional mean excess `m`, expected units are
`p * (1 + m)`. The zero mass is `1 - p`. A sale adds one unit to a negative
binomial count of mean `m` and variance `m + dispersion * m**2`. The default
`dispersion=None` estimates a common value per fit by summing
`(y - 1 - m)**2 - m` over sales and dividing by the sum of `m**2`. The
estimate uses training residuals, so a flexible in-sample fit can understate
held-out variance. Zero denominator, nonpositive estimates and dispersion
below `1e-10` use the Poisson limit. Set `dispersion=0` explicitly to use
Poisson or tune a positive value on earlier windows. The supported upper
limit is `1e8`.
