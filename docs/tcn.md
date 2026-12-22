# Choose the history seen by a temporal convolution

For daily sales, try a four-week context and a seven-day output block.
The temporal convolutional network (TCN) uses causal residual convolutions
on the context. Each successive layer can reach farther into the past.

```python
from tempfile import TemporaryDirectory
from pathlib import Path

from falak_ml import forecast

daily = "examples/daily.csv"
recipe = forecast.neural(
    "tcn", context=28, block_size=7, kernel_size=4, dilation_base=3,
    weight_norm=True, epochs=3, validation_windows=1, seed=7,
)
scores = forecast.run(
    daily, {"tcn": recipe, "weekly": forecast.seasonal(7)},
    horizon=7, windows=3,
)
print(scores.leaderboard)
with TemporaryDirectory() as work:
    archive = Path(work) / "sales.npz"
    recipe.fit(daily).save(archive)
    frozen = forecast.load_neural(archive)
    print(frozen.predict(daily, horizon=7))
```

Install [the neural dependencies](neural.md) before running the example.
The comparison refits the TCN at each forecast origin. The final fit uses
all the supplied history, and the archive stores the architecture and
weights for later inference.

## Set the receptive field

A layer with kernel width `k` and dilation `d` uses `(k - 1) * d` zeros
on the left. The output at any time sees only its own and earlier input
positions. Dilation starts at one and grows by `dilation_base` per layer.
The last encoder state spans at most `1 + (k - 1) * sum(dilations)` input
positions, bounded by the context length.

With the settings above, automatic depth picks dilations 1, 3, 9. They
cover 40 positions, enough for all 28 input days. Setting `num_layers=2`
would span 13 positions. This limit applies to the convolutional encoder.
Scaling and additional covariates can still carry information from earlier
observations.

The defaults use a width of three and double the dilation at each layer.
For a dense stack, use `dilation_base=1`. The base must be between one and
the kernel width so no positions are skipped. Kernel width runs from two
through `max(context, 3)`. Automatic depth chooses the smallest positive
layer count covering the context. The implementation limits depth to 64
layers and left padding to eight times the context length in each layer.

## Train filter magnitudes separately

With `weight_norm=True`, each temporal convolution learns a magnitude
`g` and direction `v` per output channel. Its kernel is `g * v / ||v||`,
where the norm spans input channels and time lags. This separates changes
in a filter's scale from changes in the pattern it detects. The input
projection and forecast head keep their usual weights. The number of
filters per layer is `hidden_size`.

Normalization is off by default. Choose the setting before training and
keep it fixed when resuming a checkpoint. The saved model retains both
parameters for fine-tuning. This setting leaves the receptive field and
the scaling of input observations unchanged.
