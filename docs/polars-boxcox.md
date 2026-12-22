# Model positive targets with a local Box-Cox power

When the spread of errors grows with the level, try a power transform and
compare scores in the original units. Pass `boxcox=True` to `fit_polars`,
`preprocess_polars`, `polars_cv` or `polars_run`. Each series gets its own
power estimated from targets released strictly before the training origin.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from falak_ml import forecast

days = np.arange(54)
sales = pl.DataFrame({
    "unique_id": ["hardware"] * len(days),
    "ds": days,
    "y": 50 * np.exp(days / 70 + 0.06 * np.sin(2 * np.pi * days / 7)),
})
run = forecast.polars_run(
    sales.head(52).lazy(),
    horizon=2,
    freq=1,
    windows=4,
    lags=(1, 7),
    differences=1,
    boxcox=True,
    scale="standard",
    freeze_scale=True,
)
print(run.backtest.select((pl.col("y") - pl.col("prediction")).abs().mean()))
print(run.fitted.frozen_scale)

with TemporaryDirectory() as folder:
    path = Path(folder) / "sales.falak"
    run.fitted.save(path)
    loaded = forecast.load_polars(path)
    loaded.update(sales.tail(2))
    updated = loaded.predict()
    print(updated)
    assert updated["ds"].to_list() == [54, 55]
    assert updated["prediction"].min() > 0
```

Falak divides each series by its geometric mean and estimates the exponent
by maximizing the Gaussian profile likelihood on the interval [0, 2].
It applies the power before differencing and scaling. Prediction, fitted
values and the `after_predict` callback use the original units.

By default, advancing the history recomputes the transform on the retained,
released observations at each origin. `freeze_scale=True` keeps the fitted
exponent, geometric mean and any scaling parameters until refitting.
Transfer learns them once from the destination history. Saving a supported
estimator preserves this choice and its frozen state.

Use strictly positive targets. Choose at most one of `boxcox` and `log1p`.
A prediction below the range of the power becomes zero. Falak rejects
nonpositive callback values used for recursion. A back-transformed point
forecast may differ from the conditional mean on the original scale.
