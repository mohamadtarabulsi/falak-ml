# Custom lag windows in Polars

Use `PolarsWindow` to calculate a feature from a fixed number of released
observations. For example, the range of recent sales captures volatility at a
store, while the median of recent totals captures typical demand in a region.

```python
import numpy as np
import polars as pl

from falak_ml import forecast

stores = [("c", "west"), ("a", "east"), ("b", "east")]
sales = pl.DataFrame(
    [
        dict(unique_id=key, ds=t, y=(t * t + i * t) % 11 + 2, region=region)
        for t in range(24)
        for i, (key, region) in enumerate(stores)
    ]
)
run = forecast.polars_run(
    sales.lazy(),
    windows=2,
    horizon=2,
    freq=1,
    lags=(1,),
    lag_transforms={1: [forecast.PolarsWindow("spread", 3, np.ptp, period=2)]},
    groupby=["region"],
    group_lag_transforms={1: [forecast.PolarsWindow("median", 3, np.median)]},
    strategy="recursive",
)
assert "spread_lag1" in run.fitted.feature_names
assert run.future.height == 6
print(run.future)
```

At forecast origin `t`, the spread uses values from `t-5`, `t-3` and `t-1`.
The mapping key gives the age of the newest observation. The period gives
the spacing between observations and defaults to one. If you set
`keep_last_n`, retain at least `lag + (window_size - 1) * period` rows for
each window.

Falak passes the function a tuple ordered oldest first. Historical values
must be available strictly before the origin. The regional median uses the
three preceding regional sums and waits for the latest release in each sum.
Falak skips an incomplete window without calling the function. During
recursive prediction earlier predictions can supply later windows.

## Writing a function

Supply a deterministic function returning one finite real number. Read only
the tuple passed to the function. A function that reads other rows from an
external table can introduce leakage. Use distinct names for custom windows
at the same lag. Place them directly in `lag_transforms` or
`group_lag_transforms` alongside built-in transforms.

The same settings work with `preprocess_polars` and `fit_polars`.
Custom functions run once per complete window each time features are
calculated. Prefer the built-in Polars expressions for standard statistics
on large panels. Models with custom functions support in-memory prediction,
updates and transfer. Archive saving rejects executable callbacks.

## Measure the change in a rolling median

At lag one, `Offset(term, 1)` ends the same three-point window at lag two.
Use `Combine` to subtract the previous median from the most recent one.

```python
import operator

from falak_ml.forecast import lag_transforms as lt

term = forecast.PolarsWindow("median", 3, np.median)
change = lt.Combine(term, lt.Offset(term, 1), operator.sub)
table = forecast.preprocess_polars(
    sales,
    freq=1,
    horizon=3,
    strategy="recursive",
    lags=(1,),
    lag_transforms={1: [term, change]},
)
model = table.fit()
assert model.predict().height == 9
assert table.fitted_values(model, steps=3)["horizon"].max() == 3
```

The two medians need four rows of history. Each operand must have a positive
effective lag and pass its own release check. A reused operand runs once per
window, even when several features use its result. You can mix built-in and
custom operands in the same expression. Only explicitly requested features
reach the estimator. Recursive replay and forecasting recompute the combined
feature at each step using previous predictions.
