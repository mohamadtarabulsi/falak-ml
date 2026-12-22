# Choose N-HiTS resolutions

A daily demand series can have a slow trend and a sharp weekend peak.
Use coarser blocks to learn broad movements and let a final block predict
one value per day. Fit this example from the project root after the
[neural setup](neural.md).

```python
from falak_ml import forecast

data = "examples/daily.csv"
recipe = forecast.neural(
    "nhits", context=28, block_size=7, hidden_size=16,
    pooling_kernel_sizes=(3, 2, 1), n_freq_downsample=(4, 2, 1),
    layer_widths=(8, 12, 16), num_layers=2,
    max_pool=False, epochs=3, validation_windows=2,
)
model = recipe.fit(data)
print(model.training.validation_mae)
print(model.predict(data, horizon=10))
```

Each block sees the previous block's unexplained history. It pools
nonoverlapping groups, retaining the last partial group. Choose
`max_pool=True` (default) to keep each group's peak, or `False` to average
the observations in the group. The two schedules control different sizes.

| Block | Days per pool | Pooled inputs | Downsampling factor | Backcast knots | Forecast knots |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 3 | 10 | 4 | 7 | 2 |
| Second | 2 | 14 | 2 | 14 | 4 |
| Third | 1 | 28 | 1 | 28 | 7 |

Divide the context and block lengths by the downsampling factor and round
each up to obtain the knot counts. Falak linearly interpolates the knots
to recover daily values, then subtracts the backcast from the residual
history. It sums the blocks' forecasts and adds a linear calendar and
covariate adjustment. Forecasting ten days here feeds the first seven
predictions back into the next context.

Choose the hidden width at each resolution with `layer_widths`. This example
assigns eight units to the coarse block, twelve to the middle block and
sixteen to the daily block. Each has two hidden layers with ReLU activations.
Use a single integer to share the width across blocks. The defaults are
`hidden_size` units and three layers per block. A custom list of widths
needs one entry per block after flattening the schedules. Adjust depth with
`num_layers` from 1 to 64.

Use a list or tuple of 1 to 64 positive integers per schedule. Nested
groups like `((3, 2), (1,))` flatten in order. Each entry corresponds to
one independently trained block. Pool widths cannot exceed `context`.
Downsampling must end in one to retain full output resolution. When you
supply just one schedule, the other uses ones of the same length.

Omit both schedules to retain the original three blocks and compatibility
with older weights. Their pool widths and forecast factors are 4, 2 and 1,
each capped at the context length, with a dense backcast in every block.
