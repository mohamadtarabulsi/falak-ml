# Exponential smoothing for several seasonal cycles

An hourly demand series can change with both the hour of the day and the
day of the week. `forecast.harmonic` fits a separate model to each series
and lets recent forecast errors adjust the strength and phase of its cycles.
Specify periods in **observations**. A year in daily data can be 365.25.

## Compare against a repeating week

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

t = np.arange(24 * 35)
demand = 60 + 8 * np.cos(2 * np.pi * t / 24) + 4 * np.sin(2 * np.pi * t / 168)
data = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=len(t), freq="h"),
    "y": demand + np.random.default_rng(8).normal(size=len(t)),
})
cycles = (24, 168)
models = {
    "repeat_week": forecast.seasonal(168),
    "cycles": forecast.harmonic(cycles),
}
past = forecast.backtest(data, models, horizon=24, windows=3, freq="h")
print(forecast.scores(past))
print(forecast.predict(data, models, horizon=24, freq="h"))
```

Use a complete regular grid with at least eight released values per series
at every origin. The runner refits from the available labels at each origin.
The model uses only the target history and frequency. It does not use
covariates. Compare rolling forecasts on your data before choosing periods.
`max_harmonics` limits the number of frequencies per cycle. By default each
series tries 3 and 10 and keeps the better fit, so the model can follow a
sharp morning peak. On 60 hourly series this beat a limit of 3 for 39 and lost
for 14, so compare both.

## Inspect one fit

```python
fit = forecast.fit_harmonic(data["y"].to_numpy(), cycles)
print(fit.trend, fit.alpha, fit.beta, fit.damping)
for (period, frequency), gain in zip(fit.terms, fit.gamma, strict=True):
    print(period, frequency, gain)
print(fit.predict(24))
```

`fit_harmonic` accepts a single finite vector in chronological order. Supply
only observations published before the forecast. Its `fitted` values use
parameters estimated on the entire input, so use `backtest` for evaluation.
`predict` reuses the terminal state and leaves it unchanged.

## Selection and equations

1. For a supplied period $p \geq 2$ with at least two repetitions, try
   frequencies $j/p$ for orders from 1 to `max_harmonics`, up to half a
   cycle per observation. The shortest period owns any shared frequency.
   A forward BIC screen adds Fourier pairs to an intercept and a line until
   no candidate lowers BIC. At the Nyquist frequency the sine is always zero.
   Without `max_harmonics`, do this once for 3 and once for 10.
2. Compare each retained set and a model without cycles. With
   `trend="auto"`, try a level alone, a linear trend and a damped trend.
   Choose `"none"`, `"linear"` or `"damped"` to fix the trend form.
   For each candidate, solve for its initial states by least squares and
   optimize smoothing and damping by bounded L-BFGS-B. Retain the best
   stable evaluation, including the zero-gain baseline.
3. Select the lowest corrected AIC on the same observations, counting
   initial states, gains, damping when estimated, and error variance. Skip
   candidates without enough degrees of freedom. The search is local and
   screens frequencies jointly with a line, so a weak seasonal component
   can be missed. Large harmonic limits increase fitting time. On a year of
   hourly data, `max_harmonics=3` took 0.3 seconds instead of 1.

First advance the level by the damped slope $\phi b$ and multiply the slope
by $\phi$. Rotate each seasonal pair $(c,s)$ through angle $\omega=2\pi j/p$
to $(c\cos\omega+s\sin\omega, -c\sin\omega+s\cos\omega)$.
The forecast is the advanced level plus the rotated cosine states.
For an observed error $e=y-\hat y$, add $\alpha e$ to the level,
$\beta e$ to the slope and $\gamma_p e$ to each cosine state of period $p$.
Use zero errors for future steps.

The gains satisfy $0\leq\beta\leq\alpha\leq1$. Each seasonal gain is
bounded by one divided by the total number of retained frequencies.
Damping ranges from 0.8 to 0.999 when estimated. This is an additive
variant of the trigonometric innovations model in
[De Livera, Hyndman and Snyder (2011)](https://robjhyndman.com/papers/ComplexSeasonality.pdf).
It omits Box–Cox transformations, ARMA errors and direct sine corrections.
It produces point forecasts. For empirical intervals use
`forecast.run` with enough earlier windows for calibration.
