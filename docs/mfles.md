# Forecast overlapping seasonal patterns with MFLES

A shop may see peaks every weekend and a boost from scheduled promotions.
MFLES can learn both from the same series. Use `mfles` for fixed settings
or `auto_mfles` to choose settings separately for every series and forecast
origin. The following example compares both on three held-out weeks.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

t = np.arange(84)
data = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=len(t)),
    "y": 10 + 0.03 * t + np.sin(2 * np.pi * t / 7),
})
models = {
    "fixed": forecast.mfles((7,)),
    "tuned": forecast.auto_mfles(
        (7,),
        test_size=7,
        windows=2,
        metric="mae",
        config={"trend_rate": [0.3, 0.8], "rounds": [3, 5]},
    ),
}
result = forecast.run(data, models, horizon=7, windows=3)
print(result.leaderboard)

# Inspect the four candidates for the next seven days.
panel = forecast.prepare(data)
history, future = panel.window(panel.next_date, 7, include_releases=True)
scores = models["tuned"].selection(history, future, freq="D")
print(scores[["unique_id", "rounds", "trend_rate", "score", "selected"]])
```

## Set up an evaluation

Each inner validation window scores `test_size` dates. The default width is
the forecast horizon. Use `step` to change the distance between successive
origins from the default of one window. Every training prefix needs at
least four released targets. Unreleased labels shorten the prefix and the
model forecasts across that gap before scoring the window. To include a
promotion plan, pass `known=("promotion",)` to `run` and `prepare`, supply
`known_at` and extend the data with rows for future dates, leaving `y`
empty. All covariates used at an inner origin must already be available
there. Keep release metadata intact when calling `selection` directly.

The smallest mean window score wins. Ties favor the first candidate.
Choose `mae`, `mse`, `rmse`, `mape` or the default `smape`. Both percentage
metrics return ratios. MAPE requires nonzero validation targets. SMAPE
assigns zero error when both values are zero. Compare models using the
outer leaderboard since the inner scores guided selection.

Every entry in `config` specifies alternative values of one keyword of
`mfles`. The search evaluates every combination. Omit `config` to try
linear, piecewise and robust variants, plus log-scale variants on strictly
positive series. The winner is refit using the full released prefix.

## What each round fits

The model follows the [MFLES approach described by Tyler Blume](https://deepseekpro.org/guide/time-series-forecasting-with-mfles/).
Falak starts with the median and retains each update only if it lowers the
training loss. Each pass fits the remaining errors in this order.

1. Fit Fourier terms for one period. For hourly data, use `(24, 168)` for
   daily and weekly effects. Each pass rotates to the next period with two
   complete cycles of history. Set `rounds` high enough to visit each cycle.
2. Compare a line against continuous trends with one slope change each.
   Additional passes can capture additional breaks. Use `changepoints=0`
   for a single line.
3. Regress on known covariates standardized using training rows only.
4. Smooth the residuals exponentially with coefficient `alpha`. Each
   observation updates the next fitted value. Future steps share the final
   smoothed level.

Set any component weight (`seasonal_rate`, `trend_rate`, `exogenous_rate`,
`level_rate`) to zero to skip that update. `robust=True` uses Huber loss,
iteratively reweighted regressions and clipped smoothing updates.
`multiplicative=True` fits log targets and exponentiates the forecasts
without a mean bias correction. Validation scores use the original scale.
