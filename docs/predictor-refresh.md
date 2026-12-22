# Relearn ensemble weights on new observations

Use `refresh_predictor` when the mix of models that worked last month may have
changed. Pass a fresh batch starting at the [Predictor](predictor.md)'s next
forecast date. Compare the returned predictor with the original before replacing
it. For routine updates that keep the current weights, call `update` instead.

## Refresh, save and continue

This daily example selects weights on six new dates, reserves the next 24 for
interval calibration and refits the candidates on all 80 dates. The next two
observations are still untouched when the revised forecast is issued.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

t = np.arange(82)
data = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=len(t)),
        "y": 40 + 0.2 * t + np.sin(2 * np.pi * t / 7),
    }
)
models = {
    "recent": forecast.regression(lags=(1, 2)),
    "weekly": forecast.regression(lags=(1, 7), strategy="direct"),
}
base = forecast.Predictor(2, metric="mae", horizon_weight=(2, 1))
base.fit(data[:50], models)
renewed = forecast.refresh_predictor(
    base, data[50:80], windows=3, calibration_windows=12
)
assert renewed.validation_predictions().origin.min() == base.origin
validation = renewed.validation_predictions()
calibration = renewed.calibration_predictions()
assert validation.available_at.max() < calibration.origin.min()
assert calibration.available_at.max() < renewed.origin
print(base.weights, renewed.weights)
print(renewed.predict_intervals(level=0.8))

with TemporaryDirectory() as folder:
    path = Path(folder) / "renewed.falak"
    renewed.save(path)
    current = forecast.Predictor.load(path)
    current.update(data[80:])
    print(current.predict())
```

## Size the batch

Each active series needs at least
`horizon + (windows - 1) * step + calibration_windows * horizon` new
observations. By default `step` equals the forecast horizon. Smaller steps
can reuse dates across validation origins. Calibration uses separate,
nonoverlapping blocks after validation.

Allow extra dates for delayed releases. A validation label must be available
**strictly before** the first calibration origin. One late label can shorten
the common validation period for every series. If too few new dates remain,
the refresh raises an error. Every target must be available before the
final forecast origin. Supply known inputs and their `known_at` timestamps as
in training. They must be available when each historical forecast is issued.

Pass the batch directly to `refresh_predictor` once. Calling `update` first
moves the cutoff past that batch. Use a separate later period to measure
whether the revised ensemble helps.

## What carries over

- Each completed candidate runs again, including models with zero previous
  weight. The predictor keeps its features, metric, lead weights and direction
  settings. Set `ensemble_size=1` to choose one model.
- A model that the last fit [prefers](predictor-quality.md#start-with-a-pretrained-model),
  such as `chronos` in a pretrained preset, stays unless the new dates show
  with 90% confidence that a blend is better. That takes at least three
  windows. Weights that you set yourself with `weights` are learned again.
- Earlier observations remain available for training. Fresh validation
  replaces the old scores and weights. After a transfer the new fits and
  validation use only the active panel.
- Series set apart by [`min_history`](short-items.md) or
  [`keep_ended`](ended-series.md) come along. A short series still gets its
  forecast, and joins training and validation once it has enough rows. An
  ended series still trains the models. The result equals `fit` with the same
  windows on all rows seen so far.
- The default `calibration_windows=0` clears previous calibration errors.
  Reserve enough new blocks to estimate the requested tails when calling
  `predict_intervals` or `predict_quantiles`.
- As with `Predictor.fit`, each validation or calibration origin requires
  a new fit per candidate. Use `update(refit=True)` to retrain once with
  the same weights and validation records.
