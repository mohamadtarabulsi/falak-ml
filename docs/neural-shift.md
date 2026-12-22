# Predict beyond a fixed lead time

Use `output_chunk_shift` when an order placed today can only affect demand
after a fixed delay. Each training window pairs its history with the target
block **after** the delay. The gap contributes no inputs, labels or weights
to that window. Other windows can use those dates as usual.

This example issues a forecast on January 23 using observations through
January 22. It skips January 23 and 24 and predicts January 25 and 26.

```python
import pandas as pd

from falak_ml import forecast

history = pd.DataFrame(
    {
        "unique_id": "shop",
        "ds": pd.date_range("2025-01-01", periods=22),
        "y": range(22),
        "promo": [0, 1] * 11,
        "known_at": pd.Timestamp("2024-12-31"),
    }
)
recipe = forecast.neural(
    "gru", context=4, block_size=2, output_chunk_shift=2,
    epochs=1, validation_windows=1,
)
model = recipe.fit(history, known=["promo"])
future = model.future_frame(history, horizon=2)
future["promo"] = [1.0, 0.0]
future["known_at"] = pd.Timestamp("2025-01-22")
result = model.predict(history, horizon=2, future=future)
assert result.ds.dt.day.tolist() == [25, 26]
print(result)
```

## Release rules

- Keep historical rows on a regular grid. Supply future inputs only for
  the requested target dates. All their `known_at` values must precede the
  issue date, even if the first prediction is several periods later.
- For training, each candidate window needs a target history released
  before its issue date. If using known covariates, their release timestamps
  through the end of its output block must also precede that issue date.
  Ineligible windows are dropped. Inspect the retained first target dates
  via `recipe.training_dataset(history, known=["promo"]).index`.
- With one validation window here, the validation issue date is January 19.
  The model trains through January 18 and scores January 21 and 22. A late
  observation that would change the validation gap raises an error.

## Scope

The shift counts steps of the configured frequency. The default is zero.
Use `fit` or `fit_from_dataset`, then call the fitted model directly.
The shift is saved with the model and also applies to distribution and
quantile predictions. A shifted model predicts at most `block_size` steps
in a single call. It requires a common history end across series at prediction
time. Series can start on different dates.

Recursive forecasts, custom shorter roll sizes, joint component training,
staggered prediction, `Predictor` and the standard `run` backtest use other
date conventions and reject shifted models.

## Backtest shifted paths and check calibration

Use the same history to compare sampled paths with and without rank
calibration. The first requested lead is two periods after the issue date,
so the reported horizons are 3 and 4.

```python
probabilistic = forecast.neural(
    "gru", context=4, block_size=2, output_chunk_shift=2,
    epochs=1, likelihood="gaussian",
)
paths = forecast.neural_distribution(
    history, probabilistic, known=["promo"], horizon=2, windows=2, step=2,
    calibration_windows=3, calibration_stride=1, num_samples=49, seed=4,
)
assert set(paths.raw.horizon) == {3, 4}
errors = paths.residuals(as_of="2025-01-23")
print(errors.by_horizon)
print(paths.calibration[["origin", "calibration_origin", "ds", "rank"]])
```

The outer forecasts start on January 17 and 19. For January 19, Falak
fits through January 12 and reuses those weights at calibration origins
January 13, 14 and 15. Each origin skips two days before predicting.
The overlapping calibration targets span January 15–18. Three ranks per
lead illustrate the procedure and give no coverage guarantee. Residuals
use only labels released strictly before `as_of`.

- `step` and `calibration_stride` default to the largest requested lead
  before adding the shift. `max_history` caps the released history per
  outer origin, including the reserved calibration period. A frozen model's
  cutoff must precede the first calibration origin.
- A delayed observation cannot extend this fixed gap. Falak rejects
  stale history at either type of origin. An unshifted model can forecast
  across a publication delay.
- In `neural_distribution`, supply a regular grid of known inputs
  published before issue, including intervening dates. To forecast live,
  omit `windows` and append rows with empty targets for both the gap and
  forecast dates when using known inputs. Only the target dates are
  passed to the fitted model's future input.
