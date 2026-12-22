# Fit a panel preprocessing pipeline

Use `PanelPipeline` to apply several transforms in order and restore forecasts
to the original units. This example fits a log transform per store, pools
standardization across stores, and rescales each store's planned prices.

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=60)
t = np.arange(len(dates))
sales = pd.concat([
    pd.DataFrame({
        "unique_id": store,
        "ds": dates,
        "y": size * (20 + t // 7 + t % 7),
        "price": size * (5 + t % 3),
        "known_at": "2024-12-01",
    })
    for store, size in [("north", 1), ("south", 4)]
], ignore_index=True)

pipe = forecast.PanelPipeline(
    forecast.PanelStep("boxcox", power=0),
    forecast.PanelStep(StandardScaler(), global_fit=True),
    forecast.PanelStep("robust", columns=("price",)),
)
scores = forecast.backtest(
    sales,
    {"ridge": pipe.wrap(forecast.regression(scale=False))},
    horizon=3,
    windows=4,
    known=("price",),
)
print(scores[["unique_id", "origin", "ds", "actual", "prediction"]].head())
```

At each origin, the runner keeps the common history before the first
unpublished target. It checks `known_at` for the training rows, any delay
bridge and the complete forecast horizon. All publications must precede the
origin strictly. The wrapper fits fresh transformers on that history alone,
applies the feature steps to future rows, and reverses target steps on the
model's `prediction` column before scoring. A nested validation loop inside a
model needs its own pipeline per inner fit. Wrapping the outer model fits
preprocessing only once per outer window.

## Reuse a fitted transformation

```python
fitted = pipe.fit(sales, origin="2025-02-20", freq="D")
history = fitted.training
original = fitted.inverse_transform(history)
future = sales.loc[
    sales.ds >= fitted.origin, ["unique_id", "ds", "price", "known_at"]
]
inputs = fitted.transform_future(future)
scaled = forecast.seasonal(7)(history, inputs, freq="D")
print(fitted.inverse_predictions(scaled).head())
```

Standalone `fit` uses the same published prefix and requires no future rows.
Omit `origin` to use the next period after the last observation.
`transform_future` checks the supplied covariates' publication times against
the fitted origin and removes `known_at`. Supply the full grid from the next
period after training, including a bridge for late labels. For automatic
grid construction and validation, use the wrapped model with the runner.

`transform(frame)` and `inverse_transform(frame)` operate on complete columns
without filtering by time. Row order, index and unselected columns survive
the round trip. Local fits require familiar IDs. A fully global pipeline
can apply the same parameters to new IDs.

## Choose steps

- `"standard"`, `"robust"` and `"minmax"` use the corresponding scikit-learn
  scalers. `global_fit=True` weights each training row equally.
- `"boxcox"` requires positive values. The default estimates a power per
  column between 0 and 2 after division by its geometric mean. Supply
  `power=0` for a natural logarithm or another finite fixed power to operate
  directly on the original units. A result below the range of the power
  becomes zero and one above it raises an error.
- Pass a cloneable scikit-learn transformer for custom preprocessing.
  It must return a finite dense numeric matrix with unchanged shape and
  row order. Use a separate step for the target. Target steps must implement
  `inverse_transform`, and each fit checks that it [gives the training targets
  back](target-steps.md#check-your-own-transformer). A one-way covariate
  transform still allows `inverse_predictions`.
- For long-form samples or quantiles, `inverse_predictions` restores only
  `prediction` and keeps sample and quantile identifiers. Use increasing
  target transforms to preserve quantile order. An inverse-transformed
  mean on a nonlinear scale generally differs from the original-scale mean.

## Save a fitted pipeline

Use the transforms and unscaled future prices from the previous example to
fit once and forecast later. A single file stores the transformation
parameters and the fitted regression.

```python
model = fitted.fit_regression(forecast.regression(scale=False), horizon=10)
model.save("sales.falak")
loaded = forecast.FittedPipeline.load("sales.falak")
print(loaded.predict(future=future).head())
```

Supply the covariates named in the steps, in **original units**, with a
`known_at` before the origin. Exclude `y`. For target-only pipelines, call
`loaded.predict()` without a future frame. Both `prediction` and `reference`
use original target units. Training requires labels through the period just
before the origin. For delayed publications, use `pipe.wrap` with the runner.

Saving supports the four named steps, scikit-learn's `StandardScaler`,
`RobustScaler` and unclipped `MinMaxScaler`, and estimators supported by
`forecast.save_regression`. A pipeline with your own transformer class is
[stored as a Python object](persistence.md#save-any-model).
Loaded pipelines support inference and transformation. The archive omits
the training panel, so `training` and further fitting require the source data.

Keep the file private if lag values, series identifiers or fitted parameters
are sensitive. The loader validates a versioned data format and opens
Python objects only with `trusted=True`. Checksums detect file damage. They cannot authenticate the
sender, so load files only from a trusted source.
