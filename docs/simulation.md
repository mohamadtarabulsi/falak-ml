# Test a forecast against a known process

Use `simulate_panel` for a reproducible smoke test before connecting your own
data. Each series comes with an observed history, a promotion schedule and
seven future dates by default. The last seven targets and release timestamps
are blank. The separate `truth` table lets you compare predictions with both
the realized values and the expected values under the generating process.

## Train and score

```python
from falak_ml import forecast

case = forecast.simulate_panel(length=112, series=3, horizon=7, seed=0)
result = forecast.run(
    case.frame,
    {"ridge": forecast.regression()},
    known=case.known,
    freq=case.freq,
    horizon=case.horizon,
    windows=3,
    select=False,
    ensemble=False,
    level=None,
)

scored = result.future.merge(
    case.truth, on=["unique_id", "ds"], validate="many_to_one"
)
assert len(scored) == len(result.future) == 21
print(forecast.evaluate(scored)[["model", "n", "mae", "rmse"]])
print((scored.prediction - scored.conditional_mean).abs().mean())
```

The first error summary includes unpredictable shocks. The second number
measures mean absolute distance to the conditional mean, which is also the
conditional median for this Gaussian process. Use it to check whether a change
in the model helped recover the underlying pattern. Keep the truth table
separate until scoring. Tune on `result.backtest` or a different seed.

## Control the difficulty

For series index `i` and step `t`, both starting at zero, the deterministic
part of each observation is

```text
level + slope * t + amplitude * cos(2π * (t + i) / period)
    + promotion * scheduled[i, t]
```

The binary schedule is published at the first timestamp. Each date and
series independently has a 20% chance of a promotion. Set `promotion=0` to
omit the schedule or `sigma=0` for a purely deterministic test. Period,
slope and horizon count steps on the supplied UTC calendar. For example,
use `freq="MS", period=12` for monthly data with annual seasonality.

The additive residual follows `e[t] = phi * e[t - 1] + shock[t]`, starting
with a zero residual before the first observation. Each innovation has
standard deviation `sigma`. A fraction `shared` of its variance comes from a
common shock across all series. At lead `h` the conditional mean adds
`phi**h * last_residual` to the known signal. The conditional variance is
`sigma**2` times the sum of `phi**(2 * k)` over `k = 0, ..., h - 1`.
The `conditional_std` column reports its square root.

Each observation becomes available one nanosecond before the next step.
Increasing the horizon or adding more series preserves previously generated
observations for the same seed and parameters. Increasing `length` reveals
the next part of each path. This makes it possible to compare retraining
policies on exactly the same outcomes.
