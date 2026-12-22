# Make forecasts add up

Use `forecast.aggregate` when you only forecast the individual series.
If a model also predicts the total, `forecast.reconcile` adjusts both the parts
and the total so they agree. This example fits a model to two branches and to
the chain as a whole, then estimates how reliable each forecast has been.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

sales = pd.read_csv("examples/daily.csv")
totals = sales.groupby("ds", as_index=False)["y"].sum().assign(unique_id="all")
run = forecast.run(
    pd.concat([sales, totals], ignore_index=True),
    {"ridge": forecast.model("ridge")},
    horizon=2,
    windows=10,
    direction=True,
    ensemble=False,
    select=False,
)
groups = {"all": ["east", "west"]}
adjusted = forecast.reconcile(run, groups, method="mint_shrink", level=0.8)
table = adjusted.future.pivot(index="ds", columns="unique_id", values="prediction")
np.testing.assert_allclose(table["all"], table["east"] + table["west"])
print(table)
print(adjusted.leaderboard)
```

## Choose how to distribute a mismatch

| Method | How it treats a discrepancy |
| --- | --- |
| `ols` (default) | Minimizes the sum of squared adjustments. |
| `wls` | Moves more uncertain forecasts further. Supply a positive error variance per series. |
| `wls_struct` | Uses the number of distinct leaves under each node as its variance. Requires no error history. |
| `wls_var` | Estimates each series' variance separately from released errors. |
| `mint_cov` | Uses the full sample covariance of released errors. |
| `mint_shrink` | Estimates how much to shrink the covariance toward its diagonal. Useful with short histories or many series. |
| `mint` | Uses the original fixed 10% shrinkage toward the diagonal. |

For example, if observations from a separate training period suggest the
variance for the chain is four times that of either branch, use the following.

```python
weighted = forecast.reconcile(
    run, groups, method="wls", variances={"east": 1, "west": 1, "all": 4}
)
```

## How historical errors enter the projection

Falak estimates error covariance separately for each model and lead. At each
origin, an earlier vector counts only if **every** observation in that vector
was released strictly before the origin. A delayed branch holds back the whole
vector. Learned methods start with ordinary least squares until at least two
released vectors show variation. The estimates use all released errors, even
when `calibration_window` limits how many errors inform the intervals.

For `mint_shrink`, Falak compares the estimated noise in the off-diagonal
correlations with their squared magnitudes. The resulting shrinkage fraction
is clipped to the range from zero to one. With fewer than three vectors or no
measurable correlations, the method uses just the diagonal. The calculation
updates centered moments online and needs storage quadratic in the number
of series.

Falak solves for adjustments in the space of discrepancies between totals
and their parts. Even a singular covariance matrix can give a unique solution
there. If the discrepancy covariance is nearly singular, Falak adds
`1e-8` times the largest error variance to the error covariance diagonal.
The original `mint` method always includes this diagonal adjustment.
See [Wickramasuriya, Athanasopoulos and Hyndman](https://robjhyndman.com/papers/mint.pdf)
for minimum-trace reconciliation and covariance shrinkage.

The same methods work on [joint sample paths](sample_hierarchy.md).

## Nested totals

You can define `{"national": ["east", "west"], "east": ["city", "rural"]}`
when the input contains all five series. Cycles and duplicate contributions
within a total are rejected. Observed values and the last known values used
for direction scoring must already add up. Check release times and data
quality if they disagree.

Falak returns a separate run with updated scores and intervals calibrated on
the adjusted forecasts. The point forecasts add up. Marginal interval bounds
do not generally add up, and the projection can produce negative values.
