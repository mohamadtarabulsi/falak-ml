# Choose a neural learning rate

Use a short sweep to find a plausible starting rate before training a
[neural model](neural.md). Run this example from the repository root with
`falak-ml[forecast]` and PyTorch installed.

```python
import dataclasses

from falak_ml import forecast

data = "examples/daily.csv"
recipe = forecast.neural(
    "mlp",
    context=14,
    block_size=3,
    hidden_size=8,
    batch_size=256,
    validation_windows=2,
    epochs=3,
)
result = forecast.learning_rate_test(recipe, data)
print(result.curve.tail())
print(result.suggested_rate, result.diverged)

chosen = recipe
if result.suggested_rate is not None:
    chosen = dataclasses.replace(recipe, learning_rate=result.suggested_rate)
fitted = chosen.fit(data)
print(fitted.predict(data, horizon=3))

flat = forecast.learning_rate_test(
    recipe, data, start=1e-30, end=1e-25, steps=12
)
assert flat.suggested_rate is None
```

On a CPU run with the locked dependencies, the first sweep suggested
approximately 0.0051. A fresh fit produced three forecasts for each of two
series. In the second sweep, updates were too small to change the measured
loss. Keep the configured rate or try a wider range when the suggestion is
`None`.

## Read the curve

Each step accumulates gradients over up to `accumulate_grad_batches`
minibatches, updates the weights once and measures the loss on the
first training minibatch with dropout off. The same batch makes the
readings comparable across steps. By default the sweep uses 60 optimizer
updates with rates spaced equally on a log scale from 0.00001 to 0.5.
The sweep replaces the epoch budget and scheduler. It preserves the
optimizer, clipping, training windows, weights and batch limits. The same
`known`, `past`, `static`, `categorical` and `sample_weight` arguments used
for fitting apply here. The probe discards its trained weights.

- `loss` uses the training objective. `smoothed_loss` gives 30% weight
  to the latest value and 70% to the previous smoothed value.
- `suggested_rate` is the start of the steepest qualifying five-point
  decline after warmup. At least three of four raw changes must decrease
  and the raw loss must fall across the span. The smoothed decline and
  raw improvement over the first reading must both exceed 1% of the
  initial loss magnitude, floored at 1e-8. Rates at or below `min_lr`
  are ineligible. Fewer than eight readings yield no suggestion.
- `diverged` signals a nonfinite loss or gradient norm, or an unusually
  large rise in loss. The guard stops when loss exceeds the best reading
  by more than four times the larger magnitude of the first and best
  readings, with a floor of 1e-8. The curve excludes the failing step.
  A sufficiently long prefix can still suggest a lower rate.

The probe excludes reserved validation windows. Use only data available
before the first evaluation origin when choosing a fixed rate for a
backtest. Compare against the original recipe on later origins to check
whether the change improves forecast accuracy. A lower training loss alone
cannot establish that.
