# Forecast a local trend with FourTheta

FourTheta separates trend from short-term variation. Use a linear trend
when sales tend to grow by a fixed number of units. Try an exponential
trend when a positive series grows by a roughly constant percentage.
Compare them on the same forecast dates.

```python
from falak_ml.forecast import auto_theta, four_theta, run, seasonal

models = {
    "weekly": seasonal(7),
    "AutoTheta": auto_theta(period=7),
    "FourTheta": four_theta(period=7),
    "Exp": four_theta(
        period=7, trend="exponential", combination="multiplicative"
    ),
}
result = run(
    "examples/daily.csv",
    models,
    horizon=7,
    windows=3,
    ensemble=False,
    select=False,
)
print(result.leaderboard[["model", "mae"]])
print(result.future.head())
```

On the bundled two-series example, each model forecast 42 held-out daily
values across three weekly windows. Mean absolute error in the original
units was 3.331 for Exp, 3.363 for FourTheta, 3.429 for AutoTheta and
4.167 for the weekly baseline. Use more origins and a separate final
holdout when choosing a model for your own data.

## Choose the components

- Leave `period=None` to screen lags from 2 through 24 where at least
  two cycles fit. Falak repeats the screen at each origin for each series.
  Specify `period=7` to force weekly seasonality on daily observations.
  An explicit period of two or more requires two full cycles.
- Set `seasonality="none"` or `period=1` to skip adjustment. By default,
  Falak divides by a seasonal profile for positive histories and subtracts
  a profile when the series contains zeros or negative values.
  Use `seasonality="additive"` to always subtract.
- The profile uses the whole history. `legacy=True` leaves out the first
  and last half cycle, as [version 0.7 did](theta.md).
- `theta=0` extrapolates the trend. `theta=1` applies simple exponential
  smoothing alone. The default `theta=2` gives the trend and smoothed
  line equal weight.
- `trend="exponential"` requires positive adjusted values.
  `combination="multiplicative"` requires both adjusted values and the
  fitted trend to stay positive through the final forecast date. A linear
  trend crossing zero raises an error when using a geometric blend.
- Leave `alpha=None` to fit the smoothing rate. Supply a value between
  zero and one to fix it. A rate of zero retains the mean of the second
  line, while one keeps its latest value.

Falak fits each series independently using released observations. If
publication is delayed, Falak extrapolates across the missing dates
before returning the requested horizon. These models use the target
history only.

## How the forecast is calculated

The [M4 four Theta method](https://github.com/Mcompetitions/M4-methods/blob/master/4Theta%20method.R)
and [Darts FourTheta](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.theta.html#darts.models.forecasting.theta.FourTheta)
describe the model family. Falak implements the equations with NumPy and
SciPy. It uses its own seasonal screen and smoothing fit.

Let `y` be the adjusted history and `L` the regression trend. For positive
`theta`, form the second line `z = L + theta * (y - L)`. Fit a smoothed
level `s` to this line. At each future date the forecast is
`L + (s - L) / theta`. A geometric blend applies the same two formulas
in log space, returning to the original scale before smoothing and
after combining. Finally, apply the seasonal profile at the correct
phase and restore the original units.

Falak fits the initial level by least squares for each candidate smoothing
rate. It searches a grid from zero to one in increments of 0.05 and
refines the best neighborhood with bounded scalar optimization.
By default each training window is divided by its largest absolute
observation before fitting. Set `normalize=False` to skip that step.
