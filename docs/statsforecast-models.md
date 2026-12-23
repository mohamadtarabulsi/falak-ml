# Forecast with StatsForecast

Use a configured [StatsForecast estimator](https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html)
on each series in a panel. Falak prepares the history available at each
forecast date, calls the estimator's one-shot `forecast` method and scores the
returned predictions. From a source checkout, install the optional dependency
with `python -m pip install "falak-ml[statsforecast]"`.

To keep model parameters between forecasts, see
[reuse a fitted statistical model](statsforecast-fit.md).

## Compare weekly demand forecasts

Run this example from the repository root. The two stores in the example CSV
have 13 weeks of daily observations. The test starts with 10 weeks of history,
predicts the next seven days and repeats that weekly decision twice. The final
fit uses all 13 weeks to predict the coming week.

```python
from statsforecast.models import AutoTBATS, SeasonalNaive, TBATS

from falak_ml import forecast

data = "examples/daily.csv"
models = {
    "AutoTBATS": AutoTBATS(
        season_length=7, use_arma_errors=False, use_boxcox=False
    ),
    "TBATS": TBATS(season_length=7, use_boxcox=False),
    "weekly": SeasonalNaive(season_length=7),
}
result = forecast.run(
    data,
    {name: forecast.statsforecast_model(m) for name, m in models.items()},
    horizon=7,
    windows=3,
    ensemble=False,
    select=False,
)
print(result.leaderboard[["model", "mae"]])
print(result.future)
```

Each series gets an independent copy of the estimator at each origin.
`AutoTBATS` can search over trend and damping choices. The example turns
off the Box-Cox transform and ARMA error search to keep the comparison
quick. For multiple seasonal periods, pass a list such as
`season_length=[24, 168]` on hourly observations with enough history.

## Check interval coverage

For an 80% central interval, ask for the 10th and 90th percentiles.
The same model configuration can return the native interval endpoints.

```python
bands = forecast.probabilistic(
    data,
    {
        name: forecast.statsforecast_quantiles(m, quantiles=(0.1, 0.9))
        for name, m in models.items()
    },
    horizon=7,
    windows=3,
)
table = bands.pivot(
    index=["model", "unique_id", "origin", "ds", "actual"],
    columns="quantile",
    values="prediction",
).reset_index()
covered = table["actual"].between(table[0.1], table[0.9])
print(covered.groupby(table["model"]).agg(["sum", "count"]))
```

On the bundled example with StatsForecast 2.1.1, the 42 held-out daily
values per model gave these results.

| Model | Mean absolute error | Inside 80% interval |
| --- | ---: | ---: |
| TBATS | 3.337 | 31 of 42 |
| AutoTBATS | 3.349 | 30 of 42 |
| Weekly repeat | 4.167 | 35 of 42 |

TBATS had the lowest average error. Both TBATS variants covered fewer than
80% of the observations. Repeat the comparison over more windows on your
own data before using the bounds for inventory decisions.
Omit `windows` from `probabilistic` to generate live intervals.

## Supply a promotion calendar

Models such as `ARIMA` accept known regressors. Include numeric features in
both the historical rows and the future rows. Leave `y` blank in future
rows. Set `known_at` to the latest time the chosen features for that row
became known. The [panel runner](forecast-panel.md) checks this timestamp
against every origin and uses `available_at` for delayed targets.

```python
import numpy as np
import pandas as pd
from statsforecast.models import ARIMA

t = np.arange(91)
promotion = (t % 14 < 3).astype(int)
discount = 0.1 * promotion * (1 + t // 14 % 3)
noise = np.random.default_rng(1).normal(size=len(t))
promotions = pd.DataFrame(
    {
        "unique_id": "shop",
        "ds": pd.date_range("2025-01-06", periods=len(t)),
        "promotion": promotion,
        "discount": discount,
        "known_at": pd.Timestamp("2025-01-01"),
        "y": 40 + 10 * promotion + 50 * discount + noise,
    }
)
promotions.loc[t >= 84, "y"] = np.nan  # the week to forecast

arima = ARIMA(order=(1, 0, 0))
result = forecast.run(
    promotions,
    {
        "calendar": forecast.statsforecast_model(arima, covariates=True),
        "targets only": forecast.statsforecast_model(arima),
    },
    horizon=7,
    windows=3,
    known=("discount", "promotion"),
    ensemble=False,
    select=False,
)
print(result.leaderboard[["model", "mae"]].round(2))
#           model   mae
# 0      calendar  0.75
# 1  targets only  6.58
```

`result.future` holds the forecasts for the seven blank rows.
Set `covariates=True` on either adapter to pass the known columns as `X`
and `X_future`. Falak checks the estimator's `uses_exog` flag. TBATS and
AutoTBATS require the default `covariates=False`. To give them the inputs,
wrap the adapter in [adjust_covariates](covariate-adjustment.md), which fits a
regression first. When calling an adapter directly, use the frames from
`forecast.prepare(...).window(...)` so release checks take place before
fitting.

## Choose supported probabilities

- Each probability `q` must map to a whole-percent coverage
  `abs(200 * q - 100)`. For example, 0.025 and 0.975 request level 95.
  A median requires a model returning identical endpoints at level zero.
- Falak validates both endpoints, rejects crossing intervals and preserves
  the requested probability order. Interval endpoints are marginal
  predictions for each date. They do not describe sampled paths.
- Some models only provide intervals with a configured
  [ConformalIntervals](https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/conformalprediction.html)
  object. Its `h` must cover every predicted step, including the publication
  gap. For a seven-day forecast and two unpublished days, use `h=9`.
  Falak discards the two bridge predictions before scoring.
