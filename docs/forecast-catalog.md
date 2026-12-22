# Compare named forecasting models

Run `python -m pip install ".[forecast]"` from the repository root.
Compare four approaches to next week's sales on the same six Mondays.

```python
from falak_ml import forecast

models = {
    "last week": forecast.model("seasonal", period=7),
    "direct ridge": forecast.model("ridge", strategy="direct"),
    "smoothing": forecast.model("ets", code="AAA", period=7),
    "trees": forecast.model(
        "forest",
        lags=[1, 7, 14, 21],
        estimator_kwargs={"n_estimators": 100},
    ),
}
sales = "examples/daily.csv"
rows = forecast.backtest(sales, models, horizon=7, windows=6, step=7)
print(forecast.scores(rows)[["model", "mae", "rmse"]].round(2))
```

Rank candidates on the decision you need to make. For instance, if the
order has to be placed six days in advance, check errors at lead six.
Use a [later holdout](tuning.md) to check the winner.

```python
lead = forecast.scores(rows[rows["horizon"] == 6])
winner = lead.loc[lead["mae"].idxmin(), "model"]
future = forecast.predict(sales, {winner: models[winner]}, horizon=7)
print(future[future["horizon"] == 6])
```

## Falak models

Use `forecast.model_names()` for the complete list of registered names.
Some names share a model family or select a particular configuration.
Check [history requirements, supported inputs and persistence](capabilities.md)
before choosing a candidate for a saved predictor. Other callable models,
including [custom regressors](regression.md), are listed in the
[forecasting API](forecast-api.md).
`forecast.model(name, **options)` builds a reusable candidate.
Each historical origin gets a fresh fit. Choose multiple candidates
on the command line by repeating `--model`.

If you know a model from Darts, StatsForecast, MLForecast or AutoGluon, type
its name there. The error shows the Falak call that comes closest.

```python
try:
    forecast.model("ExponentialSmoothing")
except ValueError as error:
    print(error)
```

```text
Unknown model 'ExponentialSmoothing'. Try forecast.model("ets", code="AAA", period=12). forecast.model_names() lists all names.
```

Put your own cycle in `period`: 12 for months in a year, 7 for days in a week.
Other libraries call it `season_length`, `seasonal_periods` or `K`, and take
`p`, `d` and `q` one by one where Falak takes `order=(p, d, q)`. The error for
such an option says what to pass instead.

| Names | Method |
| --- | --- |
| `seasonal` | Repeat the last `period` observations per series. The default is 7. |
| `auto_seasonal` | [Find a repeating cycle](seasonality.md) before forecasting |
| `rolling_drift`, `aggregate_baseline` | [Recent trend with optional damping](rolling-drift.md) or a [custom summary of recent values](aggregate-baseline.md) |
| `naive`, `zero` | Last observation or zero |
| `arima`, `auto_arima` | [Seasonal ARIMA with optional future inputs](statistical.md#arima-with-future-inputs) |
| `varima` | [Joint autoregression for aligned series](vector.md) |
| `sarimax`, `state_space_arima` | [State-space models fitted separately for each series](state-space.md) |
| `varmax`, `state_space_varima` | [Joint dynamics with correlated errors](state-space.md) |
| `kalman` | [A changing level and slope](kalman.md), or a linear system that you describe. [`forecast.n4sid`](n4sid.md) learns such a system from the data. |
| `prophet`, `bats`, `tbats` | [Original estimators and optional dependencies](classical.md) |
| `decomposable` | [Trend changes, calendar effects and regressors](decomposable.md) |
| `harmonic` | [Multiple seasonal patterns with exponential smoothing](harmonic.md) |
| `chronos`, `timesfm`, `toto` | Pretrained weights via [Chronos](chronos.md), [TimesFM](timesfm.md) or [Toto 2.0](toto.md) (Python 3.12+ for Toto). The first forecast downloads a checkpoint unless you supply a local path. |
| `npts` | [Seasonal resampling and conditional means](statistical.md#nonparametric-forecasts) |
| `kernel_npts` | [Weight past observations by similarity](kernel-npts.md) |
| `ets`, `auto_ets`, `auto_ces` | [Estimated and automatically selected smoothing models](statistical.md#automatic-smoothing) |
| `croston`, `croston_sba`, `croston_optimized`, `tsb`, `adida`, `imapa` | [Intermittent demand](statistical.md) |
| `mean`, `moving_average`, `drift`, `linear_trend`, `seasonal_mean`, `seasonal_trend`, `fft` | [Local levels, trends and cycles](statistical.md) |
| `auto_theta`, `four_theta`, `theta` | [Automatic Theta](theta.md) and [FourTheta](four-theta.md) |
| `mfles`, `auto_mfles` | [Multiple seasonalities and model selection](mfles.md) |
| `ewma`, `holt`, `damped_holt`, `holt_winters` | Smoothing with the same rates for every series. [`ets` fits them](statistical.md#fit-the-smoothing-rates-to-your-data). |
| `poisson`, `hurdle`, `negative_binomial` | [Pooled count forecasts](count-regression.md) for nonnegative integer targets |
| `demand` | Select levels or weekday patterns for nonnegative daily data |
| `direction` | [Classify moves](direction-model.md) as up, flat or down at each lead |
| `lag_regression` | Pooled lags, rolling windows and expanding features with a configurable regressor |
| `ridge`, `elastic_net`, `lasso`, `huber`, `knn`, `svr` | Regression on standardized features |
| `forest`, `random_forest`, `boosting`, `hist_boosting` | ExtraTrees, random forests and gradient boosting |
| `pretrained` | [Offline projections](pretrained.md) trained on generated windows |
| `ar_gru`, `ar_rnn` | [Autoregressive recurrent networks](neural-recurrent.md) |
| `nbeats_interpretable` | [N-BEATS with trend and seasonal bases](nbeats.md) |
| `gru`, `lstm`, `rnn`, `tcn`, `mlp` | [Recurrent, convolutional and dense networks](neural.md), with PyTorch installed separately |
| `nlinear`, `dlinear`, `tide`, `tsmixer`, `nbeats`, `nhits` | [Linear, mixer and residual architectures](neural.md) |
| `deepar`, `wavenet`, `simple_feedforward` | [Gaussian forecasts and sampled trajectories](neural.md#estimate-the-probability-of-an-increase) |
| `transformer`, `patchtst`, `tft` | [Attention and temporal fusion networks](neural.md) |

Regressors take [feature and strategy options](regression.md).
Set scikit-learn parameters in `estimator_kwargs`. For monthly data,
try a direct forecast with one-month and one-year lags.

```python
monthly = forecast.model(
    "random_forest",
    strategy="direct",
    lags=[1, 12],
    windows=[3, 12],
    estimator_kwargs={"n_estimators": 200, "max_depth": 8},
)
```

## Pretrained models

Use `forecast.model` with the name of a checkpoint family. Each guide lists
the extra packages, supported weights and input constraints. Load a local
checkpoint when you need to reproduce an earlier forecast.

| Catalog name | Forecasting guide |
| --- | --- |
| `chronos` | [Chronos](chronos.md) |
| `timesfm`, `timesfm3` | [TimesFM](timesfm.md) and [TimesFM 3](timesfm3.md) |
| `tirex`, `tirex2` | [TiRex](tirex.md) |
| `patchtstfm` | [PatchTSTFM](patchtstfm.md) |
| `t0` | [T0](t0.md) |
| `toto1`, `toto` | [Toto](toto1.md) and [Toto 2](toto.md) |

Coming from another library? Look up your model names in the pages for
[Darts](from-darts.md), [MLForecast](from-mlforecast.md) and
[AutoGluon](from-autogluon.md). See [migration](migration.md) for running your
existing model beside a Falak forecast on the same validation periods.
