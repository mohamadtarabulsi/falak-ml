# Plan for intermittent demand over a replenishment window

A part sells eight units on either Monday or Tuesday. The order covering
both days needs eight units. Summing the two daily 90th percentiles could
suggest sixteen. `lead_time_totals` adds the days within each simulated path
first, so every simulated two-day total in this example is eight.

## Compare two demand models, then size the next order

Here a part sells every fourth day in varying amounts. Hold out 30
nonoverlapping three-day windows, refit at each origin and compare the whole
window's demand. Replace `sales` with a regular panel of actual unit counts
to use your own data. Include each day with no sales as a zero. Leave
unobserved demand, such as during a stockout, out of that interpretation.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(180)
sales = pd.DataFrame({
    "unique_id": "part",
    "ds": pd.date_range("2024-01-01", periods=len(days)),
    "y": np.where(days % 4 == 0, 1 + days % 3, 0),
})
models = {
    name: forecast.intermittent_samples(method=name, num_samples=500, seed=7)
    for name in ["renewal", "iid"]
}

history = forecast.probabilistic(sales, models, horizon=3, windows=30, step=3)
totals = forecast.lead_time_totals(history)
print(forecast.distribution_scores(totals))
print(forecast.inventory_scores(totals, shortage_cost=4, surplus_cost=1))

orders = forecast.lead_time_orders(history, calibration=history, level=0.8)
print(orders.groupby("model")[["covered", "shortage", "surplus"]].mean())

future = forecast.probabilistic(sales, models, horizon=3)
plan = forecast.lead_time_orders(future, calibration=history, level=0.8)
print(plan[["model", "base_quantity", "n_calibration", "quantity"]])
```

On this synthetic series the mean continuous ranked probability score
(CRPS, lower is better) is about 0.36 units for renewal and 0.70 for iid.
The example deliberately has a predictable gap between sales. On a new
series, check both the score and realized costs on held-out windows.
`inventory_scores` evaluates the unadjusted cost-based quantities. With
unit shortage cost 4 and surplus cost 1, the target quantile is 4 / (4 + 1)
or 80%. The `orders` table evaluates the calibrated quantities separately.

## Simulate occurrence and size

- `method="renewal"` estimates the chance of a positive count conditional
  on periods since the last sale. Each completed wait contributes exposure
  until its sale. The unfinished final wait contributes exposure through
  the last observed period. The unknown wait before the first sale is
  excluded. At each age, `shrinkage` adds pseudo-observations at the item's
  overall sale rate. The default is one. Zero uses the empirical rate.
  Unobserved ages use the overall rate.
- `method="iid"` uses the item's observed fraction of positive periods as
  a constant sale probability. Both methods resample positive sizes with
  replacement independently of waiting times. An item with no positive
  history has all-zero paths. Neither method uses extra covariates.
- Seeded draws use a separate stream per item. Each forecast starts the
  stream again. Each draw advances or resets its own age at each step,
  including unpublished periods that precede the first scored lead.
  The simulation assumes individual items are independent.

## Read the order quantities

`lead_time_totals` accepts integer samples from `probabilistic`. Keep the
same `sample` label on all steps of a path. The input must contain every
lead from 1 through H for each origin. Counts, totals and calibrated orders
must be nonnegative whole units below 2⁵³. The result labels each aggregate
as one outcome at `horizon=1`, with `lead_time=H` and `ds` at the final
date. Its reference repeats the last published count H times. If demand
arrives late, provide the original per-period `available_at` timestamps.
The total becomes available when the last component has been released.

Pass the original multi-step samples to `lead_time_orders`. For each item
and model, it starts with the empirical quantile of total demand
(`base_quantity`). The correction uses past actual totals minus the
corresponding base quantities. A past error is eligible only when the
entire outcome was published strictly before the new origin. Use the same
forecast frequency and lead time for calibration and live decisions. Set
`window` to keep only the latest eligible outcomes in release order.

With n eligible outcomes and target level p, the correction is the
ceil((n + 1) × p)-th smallest signed error. The resulting quantity is
floored at zero. A missing quantity means the rank exceeds n. For example,
80% requires at least four released windows. Historical decisions record
whether the order covered total demand and how many units were short or
left over. This calibrates a single service level. Overlapping windows,
changing demand and serial dependence can all affect realized coverage.
The quantity is the stock required for one lead time before accounting
for stock on hand, outstanding orders or minimum lot sizes.

## Related point forecasts

For expected demand per period, `forecast.intermittent` has the
`croston`, `croston_optimized`, `croston_sba` and `tsb` variants listed in
[Darts' Croston reference](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.sf_croston.html).
TSB uses `alpha` for size and `beta` for occurrence. The `adida` and
`imapa` methods support temporal aggregation as in the
[AutoGluon time series model zoo](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-model-zoo.html).
These recipes and the count simulation above run independently of either
package. For a StatsForecast estimator with interval support see
[StatsForecast models](statsforecast-models.md).
