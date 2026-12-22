# Refit models on a schedule

Choose a schedule that matches how often you intend to retrain. The
default refits at each distinct validation date. An integer `k` refits at
dates 1, 1 + k, 1 + 2k and so on. `False` fits once for validation.

```python
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from falak_ml import forecast

data = pd.DataFrame({
    "unique_id": "a",
    "ds": pd.date_range("2025-01-01", periods=40),
    "y": np.arange(40, dtype=float),
})
data["available_at"] = data.ds + pd.Timedelta(36, "h")
data.loc[38:, "available_at"] = data.ds[38:]
model = forecast.regression(
    DummyRegressor(), lags=(1,), windows=(), ewm=(), calendar=False,
    scale=False,
)
predictor = forecast.Predictor(1).fit(
    data, {"mean": model}, cutoffs=data.ds[32:36].tolist(),
    validation_refit=2,
)
rows = predictor.validation_predictions().query("model == 'mean'")
np.testing.assert_allclose(rows.prediction, [15.5, 15.5, 16.5, 16.5])
np.testing.assert_allclose(rows.reference, [30, 31, 32, 33])
```

The first issue has labels through index 30. Lag 1 consumes the initial
observation, so the training mean is 15.5. The second issue can see index
31 but keeps the same fitted mean. At the third issue the model trains
through index 32. The reference changes at every issue.

Use `validation_refit` with `Predictor` or `StaggeredPredictor` for pooled
regressions and neural networks. Local models train independently at every
date. A change in publication delays, required leads or category encodings
can make reuse impossible. Use the default schedule in that case.

A failed refit stops the comparison by default and preserves any previously
fitted Predictor. With `on_error="skip"`, an eligible candidate failure
removes that candidate's entire validation record. Calibration and the
final full-history fit always use fresh models. There, only a model with a
weight in the ensemble still stops the run. See the
[Predictor guide](predictor.md) for details.
