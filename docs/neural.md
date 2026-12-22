# Train once and forecast with new observations

Install `.[forecast]` from the repository root. Install the PyTorch build
for your hardware separately. For a CPU environment use
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

```python
from falak_ml import forecast

recipe = forecast.neural("gru", context=21, block_size=7, epochs=30)
data = "examples/daily.csv"
result = forecast.run(data, {"gru": recipe, "weekly": forecast.seasonal(7)},
                      horizon=7, windows=4)
print(result.leaderboard)

fitted = recipe.fit(data)
fitted.save("sales.npz")
loaded = forecast.load_neural("sales.npz")
print(forecast.predict(data, {"gru": loaded}, horizon=10))
```

A recipe trains a fresh network at each origin. A fitted model reuses its
weights with the latest context. The release timestamp of the last training
input is saved in the checkpoint. Forecast origins must come after it. To
evaluate a frozen model, fit it on a prefix ending before your first
evaluation origin. A delay in target publication adds intermediate steps
before that origin. Only the requested horizon appears in the result.

## Choose a device and stop on validation error

For weekly forecasts on daily data, reserve four consecutive weeks and
choose the epoch with the lowest mean absolute error (MAE).

```python
from falak_ml import forecast

recipe = forecast.neural(
    "gru", context=21, block_size=7, epochs=50,
    validation_windows=4, patience=5, min_delta=0.1, device="auto",
)
fitted = recipe.fit("examples/daily.csv")
report = fitted.training
print(report.device, report.epochs_run, report.best_epoch)
print(report.validation_mae[report.best_epoch - 1])
```

Training defaults to `device="cpu"`. With `"auto"`, Falak tries CUDA,
then Apple MPS, then CPU. Request `"cuda"` or `"mps"` explicitly to fail
if the device is unavailable. `devices="all"` trains on
[every NVIDIA GPU](speed-and-memory.md#use-one-gpu-or-several). The selected
device runs the network and optimizer. Context normalization and fitted-model
inference run on CPU.

Wide networks can train faster in 16 bits with `mixed_precision=True`. Only
the training step changes: the layers compute in bfloat16, while the weights,
the optimizer, the validation score and the forecasts stay in 32 bits. Saved
models and checkpoints keep their format. On a test processor this helped
Transformers with 256 units and slowed down those with 64, so time both
settings. A CUDA GPU needs bfloat16 support, and `joint_neural` trains in 32
bits only.

Each validation window spans `block_size` periods. Falak trains only on
the common history released strictly before the first validation origin.
At each later origin, it updates the input context with newly released
observations, predicts across any publication gap and checks that every
required covariate was known before that origin. Each context supplies
its own scaling statistics. The score averages absolute errors over all
series and held-out dates in the original target units. To weight
training and validation by cost, pass a [sample_weight column](neural-weights.md)
to `recipe.fit`.

In this example, training stops after five epochs without an MAE drop
greater than 0.1 relative to the last improvement that reset patience.
Falak keeps the lowest-MAE epoch, including smaller gains. Without
`patience`, all epochs run unless a callback or a
[time limit](neural-training.md#stop-after-a-fixed-time) stops training.
With `validation_windows=0`, the default, training uses all released history
and returns the last epoch. Use a separate backtest for an estimate of
accuracy on unseen data.

The forecasts use the average of the weights over the latest updates. Each
update sees only a few windows, so the weights of the last update alone
depend on which windows came last. The average covers about the last tenth
of the training, and no more than the last few hundred updates. Validation
scores this average too, so the reported MAE belongs to the network that
you get. It takes no extra training. A
[custom optimizer](neural-training-options.md) is averaged in the same way.

## Resume an interrupted fit

See [schedules and callbacks](neural-training.md) to reduce the learning
rate on a plateau, track training loss or pause at the end of an epoch.

```python
from falak_ml import forecast

data = "examples/daily.csv"
path = "sales-training.npz"
first = forecast.neural("gru", epochs=5, validation_windows=4)
first.fit(data, checkpoint=path)
continued = forecast.neural("gru", epochs=15, validation_windows=4)
fitted = continued.fit(data, checkpoint=path, resume=True)
print(fitted.training.epochs_run)
fitted.save("sales-inference.npz")
```

Use a new training path for each run. Falak replaces the file after every
completed epoch with the latest weights, their average, optimizer state,
shuffle state, scores and best weights. Resuming uses the same data, releases,
frequency and recipe. You can change the device, raise the total epoch budget
or change `patience`. Here the second call runs ten more epochs. Resuming
preserves the patience counter. A script that must survive interruptions can
[start or continue with the same call](neural-training.md#run-the-same-script-again-after-an-interruption).
For repeatable results use the same hardware and PyTorch version.

Use `forecast.load_neural("sales-inference.npz")` to deploy the selected
weights. This smaller file omits optimizer state and training diagnostics,
so the reloaded model's `training` attribute is `None`.

## How the forecasts work

Each training window needs `context + block_size` periods. Series share
weights. For unconstrained real targets the model predicts changes from the
last observation in units of the context's standard deviation. Count
models use the context mean plus one as their scale. Longer horizons feed
completed blocks back as history. The last block may be partial.

If a context has two or more values and all are equal, a point forecast
stays there, because no past change shows how large a new one is. The network
still forecasts the dates on which a known input leaves the only value it
had in the context, such as the days after a closed store opens.

A `likelihood` for real values still spreads the forecast there, because a quiet
series can start to move again. It measures the spread in units of the level,
or of one for levels below one, and learns it from contexts like this one. If
the training data has few of them, the ranges can be as wide as the level
itself. A longer `context` makes such contexts rarer.

Choose an architecture with `forecast.neural(name, ...)` or use the same
name in `forecast.model` and the command line's `--model` option.

| Name | What the model learns |
| --- | --- |
| [`rnn`, `lstm`, `gru`](neural-recurrent.md) | A recurrent state, decoded with a learned embedding for each lead, plus a linear map of the past values |
| [`tcn`](tcn.md) | Residual, dilated causal convolutions over the lookback window |
| `mlp` | A dense representation of the entire history |
| [`nlinear`, `dlinear`](https://arxiv.org/abs/2205.13504) | Linear projections of centered values, with separate trend and remainder projections for DLinear. [Trend window and mean initialization](neural-linear.md) |
| [`tide`](https://arxiv.org/abs/2304.08424) | A [residual dense encoder and temporal decoder](neural-dense.md#tide) with a linear skip connection |
| [`tsmixer`](https://arxiv.org/abs/2303.06053) | Alternating [residual transformations](neural-dense.md#tsmixer) across time and features |
| [`nbeats`](https://arxiv.org/abs/1905.10437) | [Generic stacks](nbeats.md) that subtract a backcast and add a forecast at each stage |
| `nbeats_interpretable` | [Two stacks](nbeats.md) that project onto polynomial trend and Fourier seasonality, plus a linear covariate adjustment |
| [`nhits`](https://arxiv.org/abs/2201.12886) | Residual stacks with [configurable pooling and knot interpolation](nhits.md) |
| [`transformer`](neural-transformer.md) | A position-aware encoder and a masked decoder whose lead queries attend to the history |
| [`patchtst`](https://arxiv.org/abs/2211.14730) | [Configurable patches](neural-transformer.md) with a shared Transformer across channels, followed by a covariate adjustment |
| [`tft`](https://arxiv.org/abs/1912.09363) | A temporal fusion network with variable selection, LSTM encoding and decoding, gates and masked attention |
| [`deepar`](https://arxiv.org/abs/1704.04110) | [Autoregressive LSTM](neural-recurrent.md) with a choice of output distributions |
| [`ar_gru`, `ar_rnn`](neural-recurrent.md) | Autoregressive GRU and Elman RNN with teacher forcing during training |
| [`wavenet`](https://arxiv.org/abs/1609.03499) | Gated causal dilated convolutions with autoregressive outputs |
| `simple_feedforward` | Dense network estimating a separate distribution for each lead |

These are Falak implementations. They use the same input checks, window
normalization and checkpoint format. Paper-specific hyperparameters and
other libraries' checkpoint formats differ.

By default each `nbeats_interpretable` stack repeats the same learned block
three times. The seasonal basis spans the context window with up to eight
harmonics. Set `context` to the length of the cycle you want to model.

## Control the training budget and loss

```python
from falak_ml import forecast

net = forecast.neural(
    "nbeats_interpretable", context=28, block_size=7, epochs=20,
    loss="mae", optimizer="adamw", weight_decay=0.01,
    gradient_clip=0.5, batch_size=64, max_batches_per_epoch=32,
)
```

This recipe trains on at most 2,048 randomly selected windows per epoch.
Each epoch reshuffles all eligible windows. The default uses every window,
Adam, zero weight decay and a global gradient norm limit of 1. Choose
`"adamw"` for decoupled weight decay.

Long series supply more examples than short ones by default. To train
on up to 52 nonoverlapping weeks per store and reserve the final two
weeks for validation, use the following settings on daily data.

```python
from falak_ml import forecast

weekly = forecast.neural(
    "gru", context=28, block_size=7, epochs=10,
    validation_windows=2, stride=7, max_samples_per_ts=52,
)
```

Training starts with the newest complete block before validation and
works backward by `stride` observations. A store with 112 usable days
before validation contributes 12 windows after allowing for 28 days
of context. Longer histories contribute up to `max_samples_per_ts` windows.
The cap applies to each series separately in a pooled model and to the
aligned sequence of target vectors in `joint_neural`. It limits training
examples, so keep the full history for prediction.

Weight masks and `new_only` apply within this selection. Each epoch shuffles
the remaining windows before applying `max_batches_per_epoch`. Saved
models retain the spacing and cap for fine tuning. The defaults use all
eligible starts at a stride of one. These controls leave the spacing of
forecasts and validation blocks unchanged.

Point models minimize smooth L1 by default. Use `loss="mae"` to penalize
large errors linearly or `loss="mse"` to penalize them quadratically.
The loss operates on normalized targets. Models with a likelihood use
negative log likelihood or, for quantiles, pinball loss. Omit `loss` for
these models. The seed controls initialization and minibatch order.

To include promotions,
pass `known=["promotion"]` to both fit and predict. Each such row needs
`known_at` before its forecast origin. Keep the same frequency and feature
names on reload. Checkpoints store numeric weights and JSON metadata, and
load without running code. Networks with
[custom blocks](neural-custom.md) can also be [stored whole](persistence.md#save-any-model). Keep the original training recipe and data for
retraining.

## Refresh the forecast before the end of each block

A model trained with `block_size=7` normally forecasts seven steps before
feeding those predictions back as history. Set `roll_size=2` to retain just
the first two predictions, move the context forward by two steps, and
recompute. For a five-step horizon the model keeps two, two, then one.
The decoder can still use known covariates for the entire available block.
No held-out targets are inserted into the context.

```python
weekly = forecast.neural(
    "mlp", context=14, block_size=7, roll_size=2, epochs=5,
).fit(data)
refreshed = weekly.predict(data, horizon=14)
full_blocks = weekly.with_roll_size(None).predict(data, horizon=14)
```

The setting also works on `joint_neural`. Choose an integer from 1 through
`block_size` or use `None` for whole blocks. Unlike training `stride`,
`roll_size` controls recursive forecasting and validation. Shorter steps
require more model calls. Compare on held-out origins. A fitted model's
`with_roll_size` returns a copy with the same learned weights. The original
validation scores still describe the original setting. Saved models and
portable exports retain the selected step. Attention queries cover the
retained leads, while decoder feature weights include the full block.

## Sample a point forecast with Monte Carlo dropout

Train with a fraction of hidden activations randomly removed. Regular
prediction and validation use the full network. To measure how much the
output moves when hidden units are masked, call `predict_samples`.

```python
from falak_ml import forecast

data = "examples/daily.csv"
recipe = forecast.neural(
    "mlp", context=14, block_size=7, epochs=5, dropout=0.2, seed=17,
)
fitted = recipe.fit(data)
point = fitted.predict(data, horizon=14)
draws = fitted.predict_samples(data, horizon=14, num_samples=200, seed=37)
bands = fitted.predict_samples(
    data, horizon=14, num_samples=200, seed=37, quantiles=(0.1, 0.9),
)
```

The training seed controls shuffling and training masks. The sampling
seed controls separate masks for each activation, path and recursive
block. Repeating a call with the same inputs, sample count and seed
reproduces the draws on the same CPU setup. Sampling uses a copy of
the network and a local random stream, leaving point forecasts unchanged.

Use a rate from zero (off) to strictly below one on nonlinear point
models. Linear models and trained likelihoods do not accept dropout.
The sample percentiles reflect sensitivity to masked units. They omit any
explicit model for observation noise. Check coverage on held-out origins
or use `forecast.neural_samples(recipe, calibration_windows=10)` for
rolling calibration.

## Estimate the probability of an increase

```python
from falak_ml import forecast

net = forecast.neural("deepar", context=21, block_size=7, epochs=20)
draws = forecast.neural_samples(net, num_samples=500, seed=12)
paths = forecast.probabilistic(
    "examples/daily.csv", {"demand": draws}, horizon=7, windows=4
)
print(forecast.direction_probabilities(paths).head())
print(forecast.distribution_scores(paths))
```

Each row in the first output compares the simulated value with the last
released observation at the forecast origin. An estimated `p_up` of 0.7
means 350 of the 500 paths rose. Check these estimates on held-out dates
with the directional Brier score. Smaller scores indicate better
probability forecasts.

DeepAR, `ar_gru`, `ar_rnn` and WaveNet condition each step on the previous
draw. Direct models sample leads independently within each block. All feed the
simulated block back into the next one, and simulate series independently.
For marginal ranges use `quantiles=[0.1, 0.5, 0.9]` in `neural_samples`.
To forecast new dates with saved weights, pass `forecast.load_neural(path)`
as the model and omit `windows`.

## Train directly for quantiles

Every architecture supports `likelihood="quantile"`. For example, estimate
the median and an 80% interval. Compare actual coverage with 80% on dates
held out of training.

```python
from falak_ml import forecast

recipe = forecast.neural(
    "tft", context=21, block_size=7, epochs=20, likelihood="quantile",
    quantile_levels=(0.1, 0.5, 0.9),
)
data = "examples/daily.csv"
values = forecast.probabilistic(
    data, {"tft": forecast.neural_quantiles(recipe)}, horizon=7, windows=4
)
print(forecast.distribution_scores(values))
fitted = recipe.fit(data)
print(fitted.predict_quantiles(data, horizon=7).head(6))
```

The adapter also accepts a fitted model. For [unequal histories or static
features](neural-panel.md), use `fitted.predict_quantiles` with the same
future rows as `fitted.predict`.

The autoregressive models and Simple Feedforward learn one output per
probability.
The other networks share parameters across probabilities and receive the
probability as an extra input at every step. A batch with three levels
uses three copies of each window. All heads sort the predictions before
scoring them, so the returned quantiles never cross.

The point forecast is the median. When prediction depends on earlier
forecast values, these direct quantiles are conditional on feeding back
that median. Autoregressive models do this after each step, direct models
after each complete block. Publication gaps count toward these steps.
Use `neural_samples` to propagate path uncertainty across steps instead.
Within a direct block the sampler draws each lead independently.

## Choose a distribution for the target

All architectures support `likelihood`. DeepAR, `ar_gru`, `ar_rnn`,
WaveNet and Simple Feedforward default to Gaussian outputs. The remaining
architectures train a point forecast by default. To estimate a distribution,
use a recipe such as `forecast.neural("tft", likelihood="student_t")`.
These direct point models train one network per distribution parameter,
so Student t uses three networks. Attention and feature selection reports
for these models describe the first network.

Use [predict_parameters](neural-likelihoods.md) to inspect the distribution
for each series and date. The guide covers every likelihood, including
Beta and continuous Bernoulli for proportions, Gamma, exponential,
log-normal, Weibull and half-normal for amounts, Gumbel for daily peaks,
Cauchy for heavy-tailed errors and geometric for counts of failures. Other common choices follow.

| Likelihood | Suitable target | Conditional point prediction |
| --- | --- | --- |
| `"gaussian"` | Continuous values with roughly symmetric, light-tailed errors | Mean |
| `"laplace"` | Continuous values with sharp peaks and heavier tails than Gaussian errors | Mean |
| `"bernoulli"` | Events coded as zero or one | Probability of one |
| `"student_t"` | Continuous values with occasional large shocks | Mean, with learned degrees of freedom above two |
| `"poisson"` | Nonnegative integer counts with similar conditional mean and variance | Mean |
| `"negative_binomial"` | Nonnegative integer counts with variance above the mean | Mean, with learned dispersion |
| `"quantile"` | Continuous values with asymmetric errors | Median |

For counts, the network sees scaled history and learns a positive rate
multiplier. Falak converts it to a mean in the original units before
scoring the observed counts. Point forecasts can be fractional. Samples
and their empirical quantiles are always whole counts.

For the quantile head, set `quantile_levels=(0.1, 0.5, 0.9)` to train at
three levels. The default is `(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)`.
Include the median and at least one other level. Sampling interpolates between adjacent
quantiles and caps each tail at its outer predicted quantile. The
`quantiles` argument to `neural_samples` summarizes the simulated paths
at any requested levels. Those estimates include sampling variation.

## Calibrate paths on earlier forecast windows

This example uses the last eight three-day windows of released history
to calibrate each store's demand forecasts separately for days one,
two and three. The two backtest windows score later dates.

```python
from falak_ml import forecast

counts = forecast.neural(
    "deepar", likelihood="negative_binomial", context=14, block_size=3,
    epochs=15, seed=2,
)
draws = forecast.neural_samples(
    counts, num_samples=500, calibration_windows=8, seed=12,
)
paths = forecast.probabilistic(
    "examples/daily.csv", {"orders": draws}, horizon=3, windows=2
)
print(forecast.distribution_scores(paths))
```

Falak fits once per backtest origin using the prefix released before
the first calibration window. Validation for early stopping uses only
that prefix. With saved weights, the training cutoff must precede the
first calibration window. At each historical origin Falak updates the
context, checks covariate release times and simulates any reporting gap.

For each series and lead, Falak ranks the actual value among the
simulated values, breaking ties randomly. These ranks estimate the
probability integral transform (PIT). Falak interpolates their empirical
quantiles with endpoints at zero and one, then uses this map to reweight
the current draws while retaining their order across paths. The adjustment
can only select values within the simulated range. It calibrates each
marginal separately. Joint path probabilities can still be inaccurate.

Leave `calibration_windows=0` to sample directly. Use at least two draws
for calibration and compare both approaches on held-out windows. A short
calibration history gives noisy adjustments. For repeatable results keep
the recipe seed, sampling seed, sample count and input panel fixed.

For a paired comparison from the same network, see
[Inspect raw paths, adjusted paths and the calibration history](neural-distribution.md).
