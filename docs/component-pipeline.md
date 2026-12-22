# Forecast changes and recover levels

A store manager needs a range of possible daily sales in units. Fit a
log scale, subtract the value seven days earlier, then standardize each
store's weekly changes. Use the fitted pipeline to recover sales from
each simulated path **before** computing percentiles.

## Bootstrap paired changes

This example uses four weeks of released sales and reserves five days
for evaluation. Resampling one day for both stores keeps their same-day
pairing. This simple bootstrap assumes independent draws across days.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

rng = np.random.default_rng(5)
days = pd.date_range("2025-01-01", periods=33)
sales = forecast.Components(
    rng.poisson([50, 90], size=(33, 2)) + 1,
    dates=days,
    components=("north", "south"),
)
pipeline = forecast.fit_component_pipeline(
    sales,
    ({"transformer": "boxcox", "power": 0}, 7, "standard"),
    origin=days[28],
)
history = pipeline.training.to_array()
assert history.shape == (21, 2, 1)

indices = rng.integers(0, len(history), size=(5, 200))
draws = history[indices, :, 0].transpose(0, 2, 1)
changes = forecast.Components(
    draws, dates=days[28:], components=sales.components
)
levels = pipeline.inverse_transform(changes)
samples = levels.to_samples(origin=days[28], model="bootstrap")
quantiles = forecast.sample_quantiles(samples, [0.1, 0.5, 0.9])
print(quantiles.head())
```

Box-Cox with power zero takes logs, so provide strictly positive data.
Restored values in this example are continuous. To verify the fitted
transforms on held-out observations, use the same cutoff and scales.

```python
observed = sales.select(start=days[28])
held_out = pipeline.transform_future(observed)
np.testing.assert_allclose(
    pipeline.inverse_transform(held_out).to_array(),
    observed.to_array(),
)
```

## Calendars, releases and steps

- Fit once per forecast origin. Training uses the longest contiguous
  prefix where **every** component was available strictly before the
  cutoff. A publication gap ends this prefix even when later rows have
  arrived. Missing timestamps must be handled before fitting. Without
  explicit publication times, each value is available one nanosecond
  before the next period at `freq` (daily by default).
- Supply all dates after the training prefix in sequence. If the last
  two days are unpublished, predict those two days too. Invert the whole
  path and use `levels.select(start=origin)` before calling `to_samples`.
  For lags, one known history can anchor any number of simulations.
  Multiple historical draws require the same draw count and pairing.
- An integer step removes that many initial rows, across **all**
  components. For instance `(1, 7, "robust")` removes eight rows. Inverting
  the full training calendar restores them from stored initial values.
  Inverting future dates starts from the last training values instead.
- See [component transforms](component-transform.md) for named scalers,
  custom estimators, joint fitting and component selection. In a mapping
  step supply `transformer` and optionally `components`, `joint` or `power`.
  Scaling and ordinary seasonal differences preserve the regular spacing.
  Resampling between frequencies and imputation are separate operations.

The seasonal reconstruction loop adapts
[Darts 0.48.1 Diff.ts_inverse_transform](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/dataprocessing/transformers/diff.py#L242-L249)
under Apache 2.0. Falak also tracks the latest contributing release along
each seasonal path and matches forecast anchors by component name.
