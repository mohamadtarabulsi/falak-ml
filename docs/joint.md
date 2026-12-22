# Simulate and evaluate joint scenarios

When two locations draw on the same inventory, the risk of a shortage
depends on how often their peaks coincide. Use the same sample number
across locations and dates to track one possible future at each origin.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.joint import (
    joint_scores,
    mix_samples,
    sample_quantiles,
)
from falak_ml.forecast.vector import varima_samples

rng = np.random.default_rng(42)
sales = 100 + rng.normal(size=(80, 1)) * 8 + rng.normal(size=(80, 2))
history = pd.DataFrame({
    "unique_id": np.tile(["north", "south"], 80),
    "ds": np.repeat(pd.date_range("2025-01-01", periods=80), 2),
    "y": sales.ravel(),
})
models = {
    "levels": varima_samples(num_samples=300, seed=4),
    "changes": varima_samples((1, 1, 0), num_samples=200, block_length=3),
}
weights = {"levels": 0.7, "changes": 0.3}
past = forecast.probabilistic(history, models, horizon=5, windows=5, step=5)
mixed = mix_samples(past, weights, num_samples=300)
print(joint_scores(pd.concat([past, mixed], ignore_index=True)))
print(joint_scores(mixed, by=("horizon",), as_of="2025-03-20"))
print(forecast.distribution_scores(sample_quantiles(mixed, [0.1, 0.9])))

future = forecast.probabilistic(history, models, horizon=5)
paths = mix_samples(future, weights)
peak = paths.groupby(["sample", "ds"])["prediction"].sum().groupby("sample").max()
print("Chance of exceeding 220 units on any day", (peak > 220).mean())
```

## What enters each simulation

[VARIMA](vector.md) fits a vector of aligned series at each origin.
`varima_samples` draws vectors of centered fitted innovations with replacement,
keeping each date's shocks together. A block length above one draws consecutive
dates with circular wraparound. The initial conditional moving-average rows
are excluded from the draw pool. Simulated values and shocks feed later
predictions through the fitted equations, including any steps needed to bridge
a delay in publishing observations. A fixed seed repeats the random sequence
at each fit. Coefficients stay fixed across draws within a fit.

`mix_samples` chooses a model using the supplied relative weights and then
a uniformly random sample from that model. Each output draw retains
`source_model` and `source_sample` for the entire scenario. Choose weights
before the evaluation period. Sample counts may differ across models.
All models must forecast the same dates with matching metadata. The input
must be a complete series by origin by lead grid. A path's sample number
has meaning only within its own origin and model.

## Interpreting the scores

- **Energy** averages Euclidean distances to the observed vector and
  subtracts half the average distance between two different draws. This fair
  version doesn't favor a model that draws more paths. For one component it
  equals the CRPS of `distribution_scores`.
- **Variogram** compares the square root of the absolute difference between
  two observed components to its mean across samples. The score averages the
  squared discrepancies over unordered component pairs. It is undefined
  for one component and insensitive to a common shift.
- Lower is better for both. Compare identical component sets on matching
  scales. A high-volume series can dominate the results. Computing all
  distances costs quadratic time in the sample count. Variogram cost grows
  quadratically with the number of components.

By default, `joint_scores` averages over origins, with one vector per origin
covering all locations and leads. Group by `horizon` for dependence between
locations or by `unique_id` for trajectories over time. With `as_of`, the
last outcome in each scored vector must have arrived strictly before the
cutoff. `sample_quantiles` interpolates marginal quantiles and discards the
link between components. Sum paths before taking quantiles of totals.
