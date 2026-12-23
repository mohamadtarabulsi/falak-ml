# Select a Theta model for each series

Theta combines exponential smoothing with a line fitted to the history.
Use it for short histories or slowly changing trends. The dynamic versions
update the regression after every forecast step. Each fit needs at least
four released observations.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

t = np.arange(90)
data = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=len(t)),
    "y": 30 + 0.1 * t + 5 * np.sin(2 * np.pi * t / 7),
})
models = {"theta": forecast.auto_theta(period=7)}
print(forecast.predict(data, models, horizon=7))

# Inspect a single series after ensuring its labels have been released.
fit = forecast.fit_theta(data["y"], period=7)
print(fit.model, fit.alpha, fit.theta, fit.mse)
lower, upper = fit.interval(7, coverage=0.9)
print(pd.DataFrame({"lower": lower, "y": fit.predict(7), "upper": upper}))
```

Use `model="DOTM"` to request one variant. By default `auto_theta` and
`fit_theta` minimize conditional one-step mean squared error on the
adjusted training series, excluding the first two observations. Check how
well selection works at the intended horizon with `forecast.backtest`.
Training error can favor more flexible models and uses the full training
window for fixed trends and seasonal adjustment.

| Variant | Trend | Theta |
| --- | --- | --- |
| STM | Fixed | 2 |
| DSTM | Updated at each step | 2 |
| OTM | Fixed | Fitted |
| DOTM | Updated at each step | Fitted |

The implementation follows the [dynamic optimized Theta equations of
Fiorucci et al.](https://purehost.bath.ac.uk/ws/portalfiles/portal/146893676/IJF_2016_DOTM_open_access_.pdf#page=5).
For each smoothing coefficient, the fit solves for the initial level and
optional trend weight `1 - 1 / theta` by constrained least squares. A grid
and a bounded local search cover smoothing coefficients from 0.0001 to
0.9999. Optimized theta ranges from 1 to ten million.

With `period > 1` and at least two cycles, the default adjustment activates
in two cases:

- The lag-period autocorrelation of the values exceeds a one-sided 95%
  Bartlett threshold. A strong season raises that threshold, so two or three
  cycles hardly ever pass.
- The lag-period autocorrelation of the changes from one value to the next
  exceeds `1.645 / sqrt(n)` for `n` values. This finds a clear yearly season in
  two years of monthly data.

Set `seasonality=True` to force adjustment on a nonconstant history with at
least two cycles, or `False` to disable it.
Multiplicative adjustment requires positive values. Other histories use
additive adjustment. To always use additive effects, pass
`decomposition="additive"`.

A seasonal effect is the average gap between the values at one position in
the cycle and a moving average over one cycle. That average needs half a
cycle on each side. A straight line through its nearest cycle continues it to
both ends of the history, so the oldest and newest values count too. If the
values at an end lie further from the line than usual, that end counts less.

`legacy=True` leaves out both ends and tests only the values themselves, like
version 0.7 and the Theta models of StatsForecast. Predictors saved by version
0.7 keep doing that and forecast the same as before.

`ThetaFit.interval` propagates independent Gaussian innovations through the
level and any dynamic trend updates, using the fitted MSE as innovation
variance. Its bounds are pointwise and condition on the selected model,
parameters and seasonal profile. For intervals calibrated from past errors,
use the usual `level` argument in the forecast runner.
