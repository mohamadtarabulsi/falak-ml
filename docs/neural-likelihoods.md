# Inspect the distribution behind each neural forecast

Use `predict_parameters` to answer questions such as how likely a store is
to sell more than 75 units tomorrow. The example fits a negative binomial
distribution to daily counts, then computes that probability for each
store with SciPy. Follow the [neural installation guide](neural.md) first.

```python
from scipy.stats import nbinom
from falak_ml import forecast

data = "examples/daily.csv"
recipe = forecast.neural(
    "deepar", likelihood="negative_binomial", context=14, block_size=3,
    epochs=15, seed=2,
)
model = recipe.fit(data)
tomorrow = model.predict_parameters(data, horizon=1)
tomorrow["over_75"] = nbinom.sf(
    75, tomorrow.total_count, 1 - tomorrow.probs
)
print(tomorrow[["unique_id", "ds", "prediction", "over_75"]])
```

The result includes the same keys and point forecasts as `predict`, a
`likelihood` column and the named parameters for that family. Pass the same
`future=` data to either method when using
[known features](neural-panel.md). Both check release times and simulate
missing steps before the common forecast origin for unequal series.

## Choose a target and read its parameters

Training minimizes the negative log likelihood. The table gives the accepted
observations, the reported columns and the conditional point forecast.
Positive means strictly greater than zero. Falak rejects observations outside
the selected support. Choose a count law for discrete events. A continuous
density evaluates likelihood per unit of measurement.

| `likelihood` | Target | Parameters | Point forecast |
| --- | --- | --- | --- |
| `bernoulli` | 0 or 1 | `probs` = p | p |
| `poisson` | Nonnegative integers | `rate` = λ | λ |
| `negative_binomial` | Nonnegative integers | `total_count` = r, `probs` = p | rp / (1 − p) |
| `geometric` | Nonnegative integers | `probs` = p | (1 − p) / p |
| `beta` | 0 < y < 1 | `concentration1` = α, `concentration0` = β | α / (α + β) |
| `continuous_bernoulli` | 0 ≤ y ≤ 1 | `probs` = p | Mean from the density below |
| `exponential` | y ≥ 0 | `rate` = λ | 1 / λ |
| `gamma` | Positive | `concentration` = k, `rate` = λ | k / λ |
| `half_normal` | y ≥ 0 | `scale` = s | s √(2 / π) |
| `log_normal` | Positive | `loc` = μ, `scale` = σ of log y | exp(μ + σ² / 2) |
| `weibull` | Positive | `scale` = s, `concentration` = k | s Γ(1 + 1 / k) |
| `gaussian` | Real | `loc`, `scale` | Mean at `loc` |
| `laplace` | Real | `loc`, `scale` | Mean at `loc` |
| `student_t` | Real | `loc`, `scale`, `df` above 2 | Mean at `loc` |
| `gumbel` | Real, such as a daily maximum | `loc`, `scale` | `loc` + 0.5772 × `scale` |
| `cauchy` | Real | `loc`, `scale` | Median at `loc`. The mean is undefined. |

- The negative binomial counts successes before r failures. SciPy uses
  the opposite event convention, hence `1 - probs` in the example.
  The geometric distribution counts failures before the first success.
  In SciPy use `geom(probs, loc=-1)` to start at zero.
- The continuous Bernoulli has density proportional to exp(ηy) on [0, 1],
  where η = log(p / (1 − p)). Its mean is 1 + 1 / expm1(η) − 1 / η.
  At p = 0.5 the distribution is uniform with mean 0.5. The model limits
  η to [−12, 12]. Use Bernoulli for a binary outcome.
- Gamma and exponential use rates. Pass `scale=1 / rate` to SciPy.
  The model constrains log-normal σ to [0.03, 3] and Weibull k to
  [0.25, 5] for numerical stability.

- Gumbel suits the largest value in a period, such as peak daily load or
  river level, because its upper tail is longer than its lower tail. Use
  `scipy.stats.gumbel_r` for its probabilities.

For series that are shares of one total, use a
[Dirichlet forecast](joint-neural.md#forecast-shares-that-add-up-to-one).

## Follow uncertainty across steps

Each row describes the conditional forecast given the available observations
and any earlier point forecasts fed back to the network. This includes steps
across reporting delays. For a distribution that averages over possible
earlier outcomes, draw entire paths and summarize by series and date.

```python
paths = model.predict_samples(data, horizon=7, num_samples=2000, seed=3)
by_day = paths.assign(over_75=paths.prediction > 75).groupby(["unique_id", "ds"])
print(by_day.over_75.mean())
```

Direct models draw each lead independently within a block. Autoregressive
models feed back the sampled values step by step. All models feed back
each path's earlier draws across blocks. A point-only model exposes
`predict`. For a quantile model use [predict_quantiles](neural.md) to
read the fitted conditional quantiles.
