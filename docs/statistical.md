# Local statistical forecasts

These methods learn from each series' own released targets. Compare a
simple baseline with a trend or a recurring pattern before tuning a
larger model.

```python
from falak_ml import forecast

models = {
    "level": forecast.model("moving_average", window=14),
    "trend": forecast.model("damped_holt", damping=0.95),
    "weekday": forecast.model("seasonal_mean", period=7),
    "cycles": forecast.model("fft", harmonics=3, detrend=True),
}
run = forecast.run("examples/daily.csv", models, horizon=7, windows=6)
print(run.leaderboard)
```

`forecast.statistical_model(name, **options)` and `forecast.model(name,
**options)` take the same settings for the following methods. Periods and
windows are counts of observations. Set them to match the sampling rate.

| Model | Settings and behavior |
| --- | --- |
| `naive` | Repeat the most recent release. |
| `zero` | Predict zero, including when all earlier observations were positive. |
| `mean`, `moving_average` | Average the history or its last `window=7` observations |
| `drift`, `linear_trend` | Extrapolate the line through the endpoints or a least-squares line |
| `ewma` | Smooth with `alpha=0.3` |
| `theta` | Average a trend line and a smoothed line. [FourTheta](four-theta.md) fits the rate and looks for a season of up to 24 values. Set `period` if you know it. `alpha` alone ignores seasons. Version 0.7 used `alpha=0.3` |
| `holt`, `damped_holt` | Update level and trend with `alpha=0.3` and `beta=0.1`. The damped form uses `damping=0.9` |
| `holt_winters` | Add seasonal smoothing with `period=7` and `gamma=0.1` |
| `seasonal_mean`, `seasonal_trend` | Estimate a separate level or trend by position in a cycle of `period=7` |
| `fft` | Extrapolate Fourier components with `harmonics=3` and optional linear detrending (`detrend=False`) |

`naive` returns the last value exactly. Averages of equal values return
that value too, so a price that did not move is forecast as unchanged and
not as a tiny rise or fall.

The smoothing parameters in this table stay fixed across the backtest. To
choose them on earlier dates and test on a later holdout, see
[tuning](tuning.md).

### Fit the smoothing rates to your data

A smoothing rate says how fast a model forgets old values. These four names use
the same rates for every series, which makes them fast baselines. `ets` fits the
rates to each series.

| Same rates for all | Fitted to each series |
| --- | --- |
| `forecast.model("ewma")` | `forecast.ets("ANN")` |
| `forecast.model("holt")` | `forecast.ets("AAN")` |
| `forecast.model("damped_holt")` | `forecast.ets("AAN", damped=True)` |
| `forecast.model("holt_winters", period=7)` | `forecast.ets("AAA", period=7)` |

Fitting matters most with a season. The mean absolute scaled error of the last
row was 1.21 with fixed and 1.11 with fitted rates on three monthly series, 1.10
and 0.93 on 25 daily series and 2.75 and 0.95 on 15 hourly series.
[`forecast.holt_winters()`](holt-winters.md) is another model than the name
`holt_winters` above. It fits the rates with statsmodels.

## Align Fourier forecasts to the calendar

A cycle can start partway through a week. When the first forecast date is
a Tuesday, keep the earliest Tuesday in the history as the start of the
repeated signal. Fit the trend before trimming so even the oldest
observations inform its slope.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

t = np.arange(27)
data = pd.DataFrame({
    "unique_id": "shop",
    "ds": pd.date_range("2026-01-01", periods=len(t)),
    "y": 50 + 5 * np.sin(2 * np.pi * t / 7),
})
model = forecast.model("fft", required_matches=["weekday"], harmonics=1)
next_week = forecast.predict(data, {"cycle": model}, horizon=7, freq="D")
```

The default uses every observation. Pass `required_matches="auto"` to
test seasonal lags separately for each series. For example, daily data
uses annual, monthly and weekly candidates, in that order. Automatic
alignment keeps the entire history if no suitable cycle is found. An
explicit calendar match needs at least four observations after alignment.
Use `["weekday", "hour"]` for an hourly series with a weekly cycle.
Longer steps such as `2h` or `15min` look for the same cycles. Version 0.7
didn't align them, and `legacy=True` keeps it that way.

`harmonics` counts nonzero frequencies. The mean is always kept.
Use `detrend=True` for a line, `trend="poly", trend_poly_degree=2` for
a quadratic, or `trend="exp"` for log-linear growth in positive targets.
The extrapolated trend is added back to the repeated residual cycle.

## Intermittent demand

When a product sells once a week in batches of six, a useful inventory
forecast is the **average number of units needed per day**. These models
predict that rate for every lead. Use nonnegative quantities, including
actual zeros for periods with no sales. Unknown observations require a
separate treatment.

```python
import pandas as pd
from falak_ml import forecast

sales = pd.DataFrame({
    "ds": pd.date_range("2024-01-01", periods=70),
    "y": [0, 0, 0, 0, 0, 0, 6] * 8 + [0] * 14,
})
models = {
    "size and gap": forecast.model("croston"),
    "fading demand": forecast.model("tsb", beta=0.2),
    "weekly blocks": forecast.model("adida", period=7),
}
print(forecast.predict(sales, models, horizon=1))
```

- `croston` smooths order size and arrival intervals on sales days.
  `croston_sba` applies the bias correction `1 - alpha / 2`.
  Both use `alpha=0.1` by default. `croston_optimized` selects separate
  rates for size and interval by one-step squared error on released events.
- `tsb` updates the probability of an order every day, including quiet
  days. `beta` controls how quickly that probability changes. `alpha`
  smooths the size on sales days. Each defaults to 0.1.
- `adida` smooths per-period demand in complete blocks ending on the last
  released date. `imapa` averages the results for widths 1 through `period`.
  Set `period` explicitly to control the cost on very sparse series.
  By default Falak rounds the number of periods per nonzero observation
  across the full released history. All-zero histories return zero.
  For these two models and optimized Croston, Falak tries smoothing rates
  from 0.05 to 1 in steps of 0.05 and breaks ties toward the lowest rate.

## ARIMA with future inputs

Use `forecast.arima` to set the autoregressive, differencing and moving
average orders explicitly. With a seasonal order, Falak multiplies the
regular and seasonal lag polynomials. A mean is included for undifferenced
series by default. Set `constant=True` after first differencing to fit drift.

```python
from falak_ml import forecast

models = {
    "weekly": forecast.arima((1, 0, 1), seasonal_order=(0, 1, 0, 7)),
    "search": forecast.auto_arima(period=7),
}
print(forecast.predict("examples/daily.csv", models, horizon=7))
```

Falak differences the target and any `known` regressors together, fits
coefficients by conditional least squares, and forecasts future innovations
at zero. Partial correlations constrain the AR and MA polynomials. The
forecast includes any gap between the last observation and the origin.
Pass only covariates known in advance, such as a published holiday schedule.

`auto_arima` fits a list of common models to the released history of each
series and keeps the one with the lowest corrected Akaike information
criterion (AICc). The list has a random walk and a mean, AR(1), AR(2),
ARMA(1,1), ARIMA(0,1,1), ARIMA(0,1,2), ARIMA(1,1,1) and ARIMA(2,1,2).
Specifying `period` adds seasonal differences alone and together with a moving
level or an AR(1), and seasonal AR(1) and ARMA(1,1). A model that needs more
than half of the history for its lags is left out. Use `forecast.tune` for
custom order grids and a final holdout.

AutoARIMA in [StatsForecast](statsforecast-models.md) is about as accurate and
takes longer. On randomly picked series of the M4 competition the mean absolute
scaled error of `auto_arima` against AutoARIMA is 1.16 against 1.18 for 240
quarterly series, 0.95 against 0.98 for 240 monthly ones and 1.10 against
1.11 for 120 daily ones.

Set `validation` to choose by forecast errors instead. Falak then reserves so
many released observations of each series, ranks 13 simpler models by their
multi-step MAE and refits the winner on all released observations. This was
better for hourly series with less than three days of history. The search
replays publication times at the start of the validation tail. If a target
was still unpublished then, the training prefix ends before that row. Each
candidate forecasts across the gap, but only the validation tail contributes
to its score. Known inputs up to the end of the tail must have been published
strictly before the inner origin.

With `backtest` or `Predictor`, provide `available_at` for delayed targets
and `known_at` for regressors. If you call the model directly, attach
timestamps in the same row order as each frame.

```python
history = train[["unique_id", "ds", "y", "promo"]].copy()
history.attrs["forecast_releases"] = tuple(train["available_at"])
history.attrs["forecast_known_at"] = tuple(train["known_at"])
inputs = future[["unique_id", "ds", "promo"]].copy()
inputs.attrs["forecast_known_at"] = tuple(future["known_at"])
model = forecast.auto_arima(validation=7)
predictions = model(history, inputs, freq="D")
```

Without `forecast_releases`, direct calls assume each target was published
on its observation date. Direct calls with regressors and `validation`
require `forecast_known_at`. Supply only future values known at the outer
origin. If the first future dates bridge a publication gap, set
`future.attrs["forecast_origin"]` to the first date you will score.
Otherwise the first future date is the forecast origin.

Models that use the shared dense panel check supplied target releases
against both the observation date and the forecast origin. Models using
regressors also check supplied publication times in history and future.
Target-only models such as drift ignore publication times for unused inputs.

## Automatic smoothing

Try `forecast.auto_ets(period=7)` and `forecast.auto_ces(period=7)` when
daily sales may have a weekly pattern. Each series gets its own coefficients
and model structure. The default period of one disables seasonality.
Seasonal candidates require two complete cycles.

- `forecast.ets("AAA", period=7, damped=True)` fits one structure. The three
  letters specify error, trend and seasonality in that order. A means
  additive, M means multiplicative and N disables a trend or season.
  Multiplicative terms require positive data.
- `auto_ets` compares eleven of these structures and `auto_ets(forms="all")`
  compares all 30. See [the difference](#how-many-ets-structures-to-compare).
- `auto_ces` uses [complex exponential smoothing](https://openforecast.org/adam/exponential-smoothing.html)
  to evolve a level and a second state that can generate nonlinear trends.
  It compares a nonseasonal model with separate states by seasonal position,
  a shared level plus additive seasonality, and a pair of interacting
  complex states for level and season.

StatsForecast has an [AutoCES](statsforecast-models.md) of its own. The table
shows the mean absolute scaled error of both on random series of the M4
competition and on 24 days of demand in five Australian states. The settings of
`auto_ces` were chosen on other series and days. Lower is better.

| Data | `auto_ces` | `AutoCES` |
| --- | ---: | ---: |
| 1,500 yearly, 20 values each | 2.79 | 2.79 |
| 1,000 quarterly, 60 values | 1.11 | 1.14 |
| 600 monthly, 120 values | 0.89 | 0.91 |
| 146 weekly, 260 values, yearly cycle | 0.39 | 0.45 |
| 300 daily, 300 values | 1.03 | 1.05 |
| 207 hourly, 700 values | 1.13 | 1.12 |
| Half-hourly demand, 1,344 values | 1.07 | 1.08 |

The optimizer minimizes conditional Gaussian deviance. For multiplicative
errors it uses relative innovations and accounts for changing scale in the
likelihood. Every candidate skips the first seasonal cycle when scoring, or
the first observation without seasonal candidates. The selection
penalty is `2kn / max(1, n - k - 1)`, where `n` counts scored observations
and `k` counts estimated coefficients plus the innovation variance. ETS and
CES models add two points for each averaged season. ETS models also add
eight times the rate at which the trend changes. CES models add `2n` times the
distance of their second coefficient from one, where the forecast stops
drifting, and leave out coefficients that never forget an old error.

### How many ETS structures to compare

By default `auto_ets` compares two structures for each kind of series, with or
without a trend and a season, plus three additive trends that never flatten.
[Meira and colleagues](https://arxiv.org/abs/2102.13209) found that such a short
list forecasts as well as a full search. Every extra structure is one more
chance to fit noise. The table shows the mean absolute scaled error of both
searches on randomly picked series of the M4 competition, over the
competition's horizon and with at most 500 past values. Lower is better.

| M4 series | All 30 | Eleven (default) | Times faster |
| --- | ---: | ---: | ---: |
| 400 yearly | 3.30 | 3.14 | 2.3 |
| 400 quarterly | 1.24 | 1.24 | 3.7 |
| 400 monthly | 0.99 | 0.97 | 4.2 |
| 179 weekly | 1.97 | 1.99 | 2.4 |
| 200 daily | 1.03 | 1.04 | 4.2 |
| 158 hourly | 1.57 | 1.19 | 4.4 |

Medians differ by at most 4%, in either direction.
Pass `forms="all"` when a series really grows by a fixed percentage every step.


### How ETS models start

`ets` and `auto_ets` start each season at its average over all cycles, so one
odd day at the start can't shape every forecast. A trend starts with the flattest
of three lines, through all values, the first fifth and the last fifth. A fifth
means at least two cycles and ten values. If one line rises and another falls,
the trend starts flat. It then takes at least one cycle to adapt. So the morning
rise of hourly data isn't taken for growth.
`auto_ces` starts its seasons from the same averages. Without a season it runs
through the history forward and backward to find its first states.

A trend that changes fast fits a short series well, and then repeats its last
steps forever. So a trend has to improve the fit more, the faster it changes.
The mean absolute scaled error of `auto_ets` on 2,500 yearly series of the M4
competition with 20 values falls from 2.74 to 2.56. A seasonal structure also has
to earn the averages that it starts from. So `auto_ets` finds a weekly pattern
in a few weeks of noise less often.

`auto_ets` leaves out a structure with multiplicative errors when they spread by
more than 25% of the forecast. Errors that wide would reach below zero. They are
typical of hours close to zero, such as a shop at night, and such a structure
often fits those hours well and the busy hours badly. It only wins if no other
structure fits. `ets` still fits it when you ask for it by name.

With all these rules the mean absolute scaled error of `auto_ets` over 48 hours
of 207 hourly series of the M4 competition falls from 1.99 to 1.27.

The level of a multiplicative structure can't fall below zero. If `ets` reaches
zero while it adapts, it tries again from the first cycle with slower and slower
changes. So one unusual series rarely stops a run. A structure that doesn't suit
a series can still forecast badly, for example after the level drops to a tenth.
Compare it with others in a [backtest](evaluation.md) first.

Version 0.7.0 started these models from the first cycle. Models saved by it
keep doing so and forecast the same. Pass `legacy=True` to do it in a new model.

## Nonparametric forecasts

If a series often takes a small set of values, try sampling past observations.
For daily data, `period=7` limits Monday forecasts to previous Mondays.
`window=56` uses only the most recent eight weeks. With no decay each
eligible day gets the same probability. A positive `decay` multiplies the
weight at age `a` by `exp(-decay * a)` before normalization.

```python
from falak_ml import forecast

sales = forecast.prepare("examples/daily.csv")
training, grid = sales.window(sales.next_date, 14)
options = dict(period=7, window=56, decay=0.02)
point = forecast.npts(**options)(training, grid, freq="D")
sample = forecast.npts_samples(**options, num_samples=500, seed=123)
paths = sample(training, grid, freq="D")
print(paths.groupby(["unique_id", "ds"])["prediction"].mean().head())
```

`npts` propagates the exact weighted mean. `npts_samples` samples whole
trajectories, so a simulated Monday can be drawn again on later Mondays
of the same trajectory. Use `quantiles=[0.1, 0.5, 0.9]` for marginal
quantiles. Sampling is independent across series. To retain cross-series
dependence, use [joint error resampling](paths.md).
