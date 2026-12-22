# Forecast a range for intermittent demand

When an item often sells zero units, a single demand rate can hide large
replenishment errors. Use `intermittent_quantiles` to add a range based on
past forecast misses. Check the fraction of actuals below each bound at
each lead before using the range for orders.

```python
import pandas as pd

from falak_ml.forecast import (
    distribution_scores,
    intermittent_quantiles,
    probabilistic,
)

sales = pd.DataFrame({
    "unique_id": "filter",
    "ds": pd.date_range("2025-01-01", periods=56),
    "y": [0, 2, 0, 0, 4, 0, 0, 0, 1, 0, 6, 0, 0, 3] * 4,
})
models = {
    "sba": intermittent_quantiles(
        "croston_sba", quantiles=(0.05, 0.5, 0.95), max_windows=5, alpha=0.1
    )
}
past = probabilistic(sales, models, horizon=3, windows=4)
print(distribution_scores(past, by=["horizon"]))

future = probabilistic(sales, models, horizon=3)
bands = future.pivot(index="ds", columns="quantile", values="prediction")
assert (bands[0.05] <= bands[0.5]).all()
assert (bands[0.5] <= bands[0.95]).all()
print(bands)
```

Choose any method accepted by `intermittent`: `croston`, `croston_sba`,
`croston_optimized`, `tsb`, `adida`, `imapa` or `zero`. With `zero` the
forecast is no demand, so past sales themselves give the range. Use it to
check that another model beats doing nothing. Each model needs
nonnegative demand. Preserve genuine zero sales. For reporting delays, add
an `available_at` timestamp to each row.

## How the range is estimated

For each item and forecast origin, the model works backwards through at
most `max_windows` nonoverlapping blocks as long as the maximum requested
lead. Dates that bridge a publication delay do not extend those blocks.
At each block start the model fits on the contiguous prefix released
strictly before that date. If a full block cannot fit, it uses one shorter
block. At least one observed validation target after an eligible fit is
required. For example, an explicit aggregation period of two requires
at least two released observations before a validation target.

Falak adapts the [AutoGluon intermittent interval recipe](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/local/statsforecast.py#L434-L505).
For a quantile level `p` and `n` pooled absolute errors within one item,
the radius is the lower empirical quantile of errors at
`min(1, ceil(abs(2*p - 1) * (n + 1)) / n)`. Lower bounds stop at zero.
The 0.5 column holds the refitted point rate, which can differ from the
observed median. Pooling over leads gives the same interval at each lead.
Dependence, sparse data and the cap at the largest error can cause
undercoverage. The small example illustrates the calculations. Use more
origins to evaluate tail frequencies.

For totals across several periods, use [simulated paths](intermittent-paths.md)
and sum each path before computing quantiles.
