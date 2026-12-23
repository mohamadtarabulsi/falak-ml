# Measure a change in the mix of series

A predictor trained on one group of stores might move to a region with
larger stores. To find source series that resemble the new population,
give `estimate_density_ratio` one row per store. Include only descriptors
available before calibration starts.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

source = pd.DataFrame({
    "unique_id": [f"old-{i}" for i in range(20)],
    "floor_area": np.arange(20) + 20,
})
target = pd.DataFrame({
    "unique_id": [f"new-{i}" for i in range(10)],
    "floor_area": np.arange(10) + 30,
})
ratios = forecast.estimate_density_ratio(source, target, cv=5)
weights = ratios.set_index("unique_id").weight
print(ratios.groupby("domain").weight.describe())
assert weights["old-19"] > weights["old-0"]
```

Each series gets an out-of-fold probability of belonging to the new
population. The ratio equals the target odds times the number of source
series divided by the number of target series in that training split.
Logistic regression fits a separate standardizer per split. Set
`estimator="gradient_boosting"` for nonlinear relationships.

`density_ratio` shows the estimate before trimming. `weight` caps source
ratios at their 99th percentile by default. Set `clip_quantile=None` to
disable trimming. New series keep their full weight. If a few stores carry
most of the weight, collect more overlapping observations or calibrate
directly on the new stores. A classifier can detect a changed mix of stores
without detecting a change in how sales respond to floor area.

The function adapts
[MLForecast's `estimate_density_ratio`](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/conformal_prediction.py#L646-L738).
Falak also fits the standardizer inside each split, corrects for the sizes of
the two panels and returns the estimates of both.

See [Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019)
for the weighting argument. Estimated ratios, trimming and dependence
between forecast errors affect calibration. Check coverage on later dates.
