# Run a fitted neural forecast without PyTorch

Export once on the training machine and serve the same weights and forecast
horizon with ONNX Runtime on a CPU. One file contains the network, recursive
forecast steps, feature schema, category labels and training cutoff. Keep the
original Falak checkpoint for further training.

## Train and export

Install the compiler and CPU runtime with
`python -m pip install "falak-ml[onnx]"`. This example trains a
quantile model with a known promotion schedule. Replace the generated data
with your own history and future schedule in production.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

day = np.arange(60)
history = pd.DataFrame({
    "unique_id": "store",
    "ds": pd.date_range("2024-01-01", periods=len(day)),
    "y": 30 + day / 4 + 5 * (day % 7 == 0),
    "promo": (day % 7 == 0).astype(float),
    "known_at": "2023-12-29",
})
recipe = forecast.neural(
    "simple_feedforward",
    context=14,
    block_size=4,
    likelihood="quantile",
    quantile_levels=(0.1, 0.5, 0.9),
    epochs=10,
)
fitted = recipe.fit(history, known=["promo"])
forecast.export_onnx(fitted, "store.onnx", horizon=7)
```

You can also pass a model restored by `forecast.load_neural`. Each export
compares the compiled CPU graph against native forecasts on batches of one
and three artificial histories, including a constant series. Predictions
must be finite and agree within a relative tolerance of `1e-4` and an
absolute tolerance of `1e-5`. A compilation or verification failure leaves
the destination untouched.

## Serve a batch

The serving process needs
`python -m pip install "falak-ml[forecast]" 'onnxruntime>=1.22,<2'`.
Copy the ONNX file and supply the latest history. Only load files from a
trusted source. The graph contains executable operations and can expose
feature names and categorical values.

```python
from falak_ml import forecast

model = forecast.load_onnx("store.onnx")
future = model.future_frame(history)
future["promo"] = (future["ds"].dt.day_of_week == 0).astype(float)
future["known_at"] = "2024-02-29"
points = model.predict(history, future=future)
levels = model.predict_quantiles(history, future=future)
print(points)
print(levels)
```

The first forecast date must follow the training cutoff. History may vary
in length across series. Each needs at least the fitted context and all
must end on the same date. For staggered ends use native prediction, which
can also forecast intermediate bridge dates. Known covariates must have
been released strictly before the first forecast date. Past-only features
are masked throughout the future. Static features must remain constant
within an ID and categorical values must belong to the fitted vocabulary.
Omit `future` if the model has no known covariates.

## Supported outputs

- Point models return predictions in the original units.
- Gaussian heads return the conditional mean.
- Quantile heads return the median for `predict` and all trained levels for
  `predict_quantiles`. Later predictions condition on earlier median feedback.
  These quantiles do not integrate over sampled paths.

Other likelihoods, sampling, parameter reports and training require the
native checkpoint. Export is available across the native neural catalog
for the heads above. Operator support depends on the installed compiler
and runtime. Check forecasts on representative inputs before deployment.
Each graph has one fixed horizon. Longer horizons increase the number of
unrolled blocks, compilation time and file size. A conditional TSMixer
reads the inputs of a whole block, so its horizon has to end with a block.

## Tensor interface

For non-Python consumers, the graph uses ONNX opset 18, float64 inputs and
outputs, dynamic batch size `B`, fixed context `C` and fixed horizon `H`.
Inspect `model.session.get_inputs()` and `model.session.get_outputs()` for
the exported shapes. Calling the graph directly bypasses date, release and
feature validation. Enforce these checks before constructing tensors.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `targets` | `[B, C]` | Last observed values, oldest first |
| `covariates` | `[B, C + H, F]` | History then future, omitted if no channels |
| `prediction` | `[B, H]` | Forecasts in date order |
| `quantiles` | `[B, H, L]` | Quantile heads only, levels in increasing order |

The `falak_ml` metadata entry holds the JSON schema. Build covariate
channels in this order.

1. Numeric known features in fitted order.
2. If enabled, seven calendar channels. Compute fractions of a day, week
   (Monday is zero, weekday divided by seven) and year (elapsed days
   including fractional day divided by days in year). Include the sines
   of the three fractions times 2π, then the cosines, then a weekend flag.
3. If present, past-only values and one availability flag. Use one for
   observed rows and zero for future rows. Fill future past-only values
   with zero.
4. Numeric static values, followed by one-hot categories in vocabulary
   order. Repeat static channels at every date.

Pass numeric inputs in the units of the training data. A graph with
`"version": 1` in its metadata comes from an earlier release. It expects
past-only and numeric static values as `sign(x) * log1p(abs(x))`.
`load_onnx` prepares the inputs of both versions.

The graph applies per-window normalization and inverse target scaling.
