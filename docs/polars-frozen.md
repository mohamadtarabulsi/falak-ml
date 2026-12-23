# Keep the training scale fixed in Polars

A spike in sales can change the mean and standard deviation of a store's
history. With `freeze_scale=True`, the spike changes the model's lag inputs
while the center and spread stay fixed until the next fit. Use this option
when you want a given sales value to have the same scaled value throughout
deployment.

Install the `columnar` extra. This example fits on 28 days of sales and
restores the model after a one-day promotion.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from falak_ml.forecast import PolarsFitted, fit_polars

sales = pl.DataFrame({"ds": range(28), "y": [100 + d % 7 for d in range(28)]})
model = fit_polars(
    sales,
    freq=1,
    horizon=3,
    lags=(1, 7),
    scale="standard",
    freeze_scale=True,
)
training_scale = model.frozen_scale
assert training_scale["center"].to_list() == [103.0]

model.update(pl.DataFrame({"ds": [28], "y": [250]}))
with TemporaryDirectory() as directory:
    path = Path(directory) / "sales.falak"
    model.save(path)
    restored = PolarsFitted.load(path)
    assert restored.frozen_scale.equals(training_scale)
    print(restored.predict())
```

## Which observations count?

Each fit uses the retained training history of each series, limited by
`max_history` when set. Only targets released strictly before the forecast
origin count. Scaling follows any log and difference transforms. The center
and spread depend on the chosen method.

| `scale` | Center | Spread |
| --- | --- | --- |
| `"standard"` or `True` | Mean | Population standard deviation |
| `"robust"` | Median | Interquartile range |
| `"minmax"` | Minimum | Maximum minus minimum |
| `"mean_abs"` | Zero | Mean absolute value |

Zero spread becomes one. New values can exceed the original range.
`sample_weight` affects the estimator fit only. Set an explicit scaling
method when enabling `freeze_scale`.

## When the scale changes

- `polars_cv` and `polars_run` learn new scales on refits. With `refit=3`,
  the first three validation origins share a scale. The fourth fits a new
  one. The final model in `polars_run` always uses a fresh fit.
- `update` and `resume` retain the frozen scale while advancing lags and
  the latest values used to undo differences. A history checkpoint needs
  its original fitted model. Saving the model includes its scale even when
  the training rows have rolled out of the retained history.
- `subset` keeps the selected series' scales. `transfer` initializes each
  new series from its own released history and freezes those values.
- The default `freeze_scale=False` recomputes enabled scales at each
  origin. Existing adaptive archives keep that behavior. The
  `frozen_scale` property returns `None` in this mode.
