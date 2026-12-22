# Scale a panel and restore forecast samples

`fit_component_transform` learns a reversible scale for each named series
in [Components](components.md). It works on observed values and on simulation
arrays with a sample axis. To report uncertainty in the original units,
invert **each sample** before taking quantiles. This preserves dependence
between series even when a transformation mixes them.

## Forecast two series

The example uses the first two weeks to fit a scale and fixes it for five
later evaluation windows. A weekly baseline provides historical errors for
[forecast paths](joint.md). Replace `sales` with your own aligned history.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = pd.date_range("2025-03-01", periods=36)
rng = np.random.default_rng(812)
sales = forecast.Components.from_array(
    rng.poisson([25, 180], size=(len(days), 2)),
    dates=days,
    components=["north", "south"],
)
scale = forecast.fit_component_transform(sales, origin=days[14])
assert scale.summary().n_samples.tolist() == [14, 14]
scaled = scale.transform(sales)
result = forecast.run(
    scaled.to_frame(),
    {"weekly": forecast.seasonal(7)},
    horizon=3,
    windows=5,
    level=None,
    ensemble=False,
    select=False,
)
draws = forecast.paths(result, model="weekly", num_samples=200, seed=2)
restored = scale.inverse_samples(draws)
bands = forecast.sample_quantiles(restored, [0.1, 0.5, 0.9])
assert len(bands) == 2 * 3 * 3
print(bands[["unique_id", "ds", "quantile", "prediction"]].head())
```

`inverse_samples` expects matching dates, horizons and sample IDs across
components for each model. It restores `prediction` and any `reference`
and `actual` fields, so supply all three in the transformed units. It keeps
the input row order, model names and sample IDs. A forecast issued before
the fitted cutoff is rejected. Other columns are copied unchanged. Recompute
intervals, errors and metrics in original units after inversion.

## Choose what to fit

- Use `transformer="standard"` (default), `"robust"`, `"minmax"` or
  `"boxcox"`. Box-Cox requires positive observations. Pass `power=0` for
  a natural log or omit it to estimate the exponent.
- Set `components=["north"]` to leave other series unchanged. Lookup uses
  names, even if the component order changes.
- Pass a list of histories to pool matching labels across datasets. Each
  released date and sample pair has equal weight. Histories can have
  different dates and sample counts. Select shared names explicitly if
  their label sets differ.
- Pass `joint=True` for a single fit on aligned vectors of components.
  A late release in any selected series excludes the whole vector for that
  date. By default each component uses its own publication times.

The next fit rotates and whitens the two series together. Component labels
now identify coordinate positions. Restore the original units before
interpreting those labels as stores.

```python
from sklearn.decomposition import PCA

rotation = forecast.fit_component_transform(
    sales, origin=days[14], transformer=PCA(whiten=True), joint=True
)
rotated = rotation.transform(sales)
original = rotation.inverse_transform(rotated)
np.testing.assert_allclose(original.to_array(), sales.to_array())
```

A custom estimator must be cloneable, return a dense matrix of the same
shape and apply its learned rules independently to every row. Fitting
checks the round trip on training observations. Use an invertible transform
on the full range of values you plan to forecast. Clipping, dimension
reduction or rolling operations across rows can invalidate that guarantee.

## Publication times

Only releases strictly before `origin` enter the fit. With no explicit
`available_at`, regular timestamps use the last nanosecond of each UTC
period (`freq="D"` by default). Supply real release times for delayed
reports and irregular dates. `summary()` shows each component's sample
count and latest training release.

A transformed value cannot be available before both the latest training
release and the latest input it depends on. Inversion preserves these
limits. Static metadata and unselected values are retained. Fit before
the first evaluation window, as above, or fit separately at each origin
and invert that origin's predictions with its own fit.
