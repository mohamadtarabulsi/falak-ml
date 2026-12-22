# Forecast series that drift together

Two sensors measure the same changing signal. Each reading can wander
for months, while the difference stays near the calibration offset.
A vector error correction model (VECM) estimates this kind of relationship.
When a gap grows, the fitted relationship can pull both forecasts back
toward equilibrium.

## Compare forecasts on held-out dates

Here the sensors share one random walk. Their difference is stationary,
so we use one long-run relation (`rank=1`). Compare that model to an
unrestricted vector autoregression on first differences. Each origin
uses only readings available by then.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

rng = np.random.default_rng(28)
dates = pd.date_range("2024-01-01", periods=300)
signal = 25 + rng.normal(scale=0.4, size=len(dates)).cumsum()
data = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": dates,
                "y": signal + offset + rng.normal(size=len(dates)),
            }
        )
        for name, offset in [("north", 2), ("south", -1)]
    ],
    ignore_index=True,
)
comparison = forecast.run(
    data,
    {
        "equilibrium": forecast.vecm(),
        "differences": forecast.varima((1, 1, 0), alpha=0),
    },
    horizon=5,
    windows=20,
    step=5,
    ensemble=False,
    select=False,
    level=None,
)
print(comparison.leaderboard[["model", "n", "mae"]])
```

Across 20 disjoint five-day windows and two sensors, the mean absolute
errors in this simulation were 1.035 for error correction and 1.107
for the differenced model. The data generator deliberately gives the
sensors a stable gap. Check that relationship on earlier training data
before choosing the model for real measurements. To compare candidates,
reserve a final period after model selection.

## Forecast a difference

Pair sites within each path before computing the upper percentile of
the gap. This keeps shared shocks in the calculation.

```python
samples = forecast.probabilistic(
    data,
    {"paired": forecast.vecm_samples(num_samples=100, seed=5)},
    horizon=5,
    windows=1,
)
sites = samples.pivot(
    index=["ds", "sample"], columns="unique_id", values="prediction"
)
print((sites.north - sites.south).groupby("ds").quantile(0.9))
```

## Settings and input requirements

- Use `vecm()` for conditional means, `vecm_quantiles()` for marginal
  Gaussian quantiles, or `vecm_samples()` for joint paths. All three
  accept `rank`, `lags` and `deterministic`. The default quantile levels
  are 0.05, 0.5 and 0.95. The sampler defaults to 1,000 paths with seed 0.
- `rank` is the number of independent stationary combinations of levels.
  It defaults to one and must be less than the number of series. For
  unrelated random walks or stationary levels, consider a
  [vector autoregression](vector.md) on changes or levels respectively.
- `lags` counts lagged first differences and defaults to one. Setting
  it to zero leaves only the correction and any deterministic inputs.
  The corresponding autoregression on levels has order `lags + 1`.
- `deterministic="ci"` includes a constant in the long-run relations.
  Use `"co"` for an unrestricted intercept in each change equation or
  `"n"` to omit both.
- Use aligned series and enough history for a full-rank design. Exact
  collinearity, redundant constants and deterministic innovations can
  make the fit unidentified. The implementation rejects these cases.
- Pass numeric controls via `known=("name",)`. Each distinct history
  within a named control enters all change equations at the target date.
  A control shared across sites in training must stay shared through
  the forecast window. Supply `available_at` for delayed readings and
  `known_at` for controls. The runner forecasts across any release gap
  before returning the requested leads. It requires controls throughout
  that gap and the forecast window to be known at issue time.

## Estimation and checks

The fit removes short-run terms using QR decomposition and estimates
the cointegrating space by canonical correlation. The level recursion
propagates the full fitted innovation covariance across dates and
series. Both distribution outputs condition on fixed parameters,
known controls and independent Gaussian innovations across dates.
Check coverage on held-out observations, especially around regime
changes or shifts in sensor calibration.

The [numerical tests](../tests/test_forecast_error_correction.py) compare
means and interval endpoints against the independent
[statsmodels VECM](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.vecm.VECM.html)
fit and [prediction method](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.vecm.VECMResults.predict.html).
They also replay common random shocks through its fitted autoregression
to check path values. Falak's fit and prediction use NumPy and SciPy.
