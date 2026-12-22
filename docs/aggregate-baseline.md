# Build a custom baseline from recent values

A store has occasional large orders. Compare its recent average with a
median and a trimmed mean that drops the highest and lowest daily totals.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast


def trimmed_mean(window):
    return np.sort(window)[1:-1].mean()


sales = pd.DataFrame(
    {
        "unique_id": "store",
        "ds": pd.date_range("2025-02-01", periods=56),
        "y": np.tile([9, 10, 11, 10, 9, 11, 55], 8),
    }
)
models = {
    "average": forecast.aggregate_baseline(7, block=2),
    "median": forecast.aggregate_baseline(7, reducer="median", block=2),
    "trimmed": forecast.aggregate_baseline(7, reducer=trimmed_mean, block=2),
}
result = forecast.run(sales, models, horizon=5, windows=4)
print(result.leaderboard[["model", "mae"]])
print(result.future)
```

Each reducer sees a copy of the most recent seven targets for one series,
ordered oldest to newest. It must return a single finite number in target
units. The built-in reducers are `mean`, `median`, `min`, `max` and `sum`.
Inputs can include numeric covariates for comparison models. This baseline
uses only the targets.

For `block=2`, the first two dates get the same forecast. At step three,
the baseline recomputes the statistic using five observed values and both
prior predictions. It repeats this process through the remaining horizon.
If publication is delayed, the unreleased dates count toward those blocks
and Falak scores only the requested dates. Each series needs at least
`window` released observations at the earliest forecast origin.

Use `block=1` for a moving statistic. With `reducer="mean"`, this matches
`forecast.statistical_model("moving_average", window=7)` for a seven-step
window. Set the block length to cover the full horizon and any publication
gap to keep one value throughout.

This implements the blockwise idea in Darts'
[GlobalNaiveAggregate](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/global_baseline_models.py)
with NumPy reductions and per-series callables.
