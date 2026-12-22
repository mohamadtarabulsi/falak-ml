# Weight training examples

Use a column of training weights to give some forecast errors more influence.
For example, a shop may want to emphasize its busiest days.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

history = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=84),
    "y": 8 + np.arange(84) % 7,
})
history["importance"] = np.where(history.ds.dt.day_of_week >= 5, 3.0, 1.0)
prepared = forecast.preprocess_regression(
    history,
    forecast.regression(strategy="direct"),
    horizon=7,
    sample_weight="importance",
)
print(prepared.to_frame()[["ds", "sample_weight"]].head())
fitted = prepared.fit()
print(fitted.predict())
```

Pass the same `sample_weight` argument to `fit_regression` for a one-step fit.
The weight follows the target date for each series and lead, including when
training a stacked model. Supply a finite, nonnegative value available with
each target. Every lead must retain a positive weight somewhere in its
eligible training rows. Keep the weight column separate from features.
Prediction and history updates do not need it.

Falak passes the original weights to the estimator and to pipeline steps
that accept `sample_weight`, including the default feature scaler. The final
estimator must support weights. Per-series target scaling and target
transformations use the full retained history. Zero-weight observations
can still contribute to lags and rolling features.
