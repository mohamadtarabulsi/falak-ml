# Compare a GRU with ridge

Install Falak with the `forecast` extra and a PyTorch build for your machine.
This example uses CPU training. Start with a daily series and hold out the
last two observations to simulate tomorrow's update.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

x = np.arange(54)
rows = pd.DataFrame(
    {
        "unique_id": "train",
        "ds": pd.date_range("2025-01-01", periods=len(x)),
        "y": 5 + 0.3 * x + np.sin(x),
    }
)
models = {
    "network": forecast.neural(context=5, hidden_size=4, epochs=1, seed=42),
    "ridge": forecast.regression(),
}
predictor = forecast.Predictor(2).fit(
    rows.iloc[:-2], models, windows=2, calibration_windows=10
)
print(predictor.fit_summary())
print(predictor.weights)
print(predictor.predict(model="network"))
print(predictor.predict_intervals())
```

`windows` controls the rolling comparisons used for selection. The next ten
windows provide separate calibration errors for the selected forecast.
One epoch keeps this example quick. Use a longer history and tune the
training schedule before drawing conclusions about which model to deploy.

## Restore and update

The saved predictor includes the architecture, learned parameters, regression
state, training history and calibration data. Loading a neural member requires
PyTorch. Updates move the forecast origin. To train on the new observations
with the selected blend weights, call `refit_full()`.

```python
with TemporaryDirectory() as directory:
    path = Path(directory) / "demand"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        restored.predict_intervals(), predictor.predict_intervals()
    )
    restored.update(rows.iloc[-2:])
    print(restored.predict())
    restored.refit_full()
    print(restored.predict())
```

Use the same feature columns across candidates. Neural members support
`known`, `past`, `static` and categorical features. If a future feature is
available only at some forecast steps, use a regression with
`known_by_horizon` or restrict the features to their shared availability.
See [Predictor](predictor.md) for transfer and validation options.
