# Choose a trend and seasonal basis with N-BEATS

Use `nbeats_interpretable` for a polynomial trend and a repeating seasonal
pattern. With a context of 28 days, Fourier frequency four has a seven-day
period. The example trains a linear trend with four frequencies and predicts
ten days in two blocks.

```python
from falak_ml import forecast

data = "examples/daily.csv"
recipe = forecast.neural(
    "nbeats", generic_architecture=False, context=28, block_size=7,
    trend_polynomial_degree=1, num_harmonics=4, num_layers=2,
    num_blocks=2, layer_widths=(8, 16), validation_windows=2, epochs=3,
)
model = recipe.fit(data)
print(model.training.validation_mae)
print(model.predict(data, horizon=10))
```

In each stack a block learns two sets of coefficients from the input. The
first reconstructs the past (the backcast), which the block subtracts
from its input. The second produces a forecast, summed across all blocks.
The same weights are reused within each interpretable stack. The trend stack
comes first, then the seasonal stack. Both include a constant term. Any
calendar or other covariates supply a separate linear correction. These
components operate in the normalized space used for [training](neural.md).

- `trend_polynomial_degree` sets the highest power of time from 0 to 16
  (default 2). Time is divided by the larger of context and block size.
- `num_harmonics` ranges from 1 to half the context, rounded down. The
  default uses up to eight frequencies. For even contexts the highest
  possible frequency contributes only a cosine, since its sine is zero
  on the sampling grid.
- `num_blocks` controls the repeats per stack (default 3). Each block
  has `num_layers` hidden layers (default 2). `layer_widths` accepts a
  single width or a width for each of the two stacks. Both default to
  `hidden_size`.

## Learn a free-form forecast

For irregular patterns use the default generic architecture. Here each
block has independent weights and learns its own unrestricted backcast
and forecast projections. Compare on the same rolling origins before
choosing the basis.

```python
generic = forecast.neural(
    "nbeats", context=28, block_size=7, num_stacks=2, num_blocks=2,
    num_layers=2, layer_widths=(8, 16), validation_windows=2, epochs=3,
)
print(generic.fit(data).training.validation_mae)
```

Generic defaults give three stacks of one block each, with three hidden
layers of width `hidden_size`. A list of widths implies the number of
stacks if `num_stacks` is omitted. Both architectures support up to
64 blocks in total and 64 hidden layers per block.

See [N-BEATS](https://arxiv.org/abs/1905.10437) for the original
double-residual architecture.
