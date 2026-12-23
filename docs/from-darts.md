# Move from Darts to Falak

Look up your Darts model or option and copy the line next to it. The names
are those of Darts 0.48.1.

```sh
python -m pip install "falak-ml[forecast]"
```

Run this from the repository root. Some models need one more package. The
tables name the extra to install, for example `.[forecast,prophet]`.

## The same job in both libraries

Two shops, daily sales. Test two models on the last six weeks, then forecast
next week. In Darts:

```python
import numpy as np
import pandas as pd
from darts import TimeSeries
from darts.metrics import mae
from darts.models import LinearRegressionModel, NaiveSeasonal

table = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
series = TimeSeries.from_group_dataframe(
    table, "unique_id", "ds", "y", drop_group_cols="unique_id", freq="D"
)
lags = LinearRegressionModel(lags=[-1, -7, -14])
weeks = dict(start=49, forecast_horizon=7, stride=7, last_points_only=False)
for model in (NaiveSeasonal(K=7), lags):
    errors = model.backtest(
        series, **weeks, metric=mae, apply_globally=model is lags
    )
    print(np.mean(errors).round(2))
lags.fit(series)
print(lags.predict(7, series=series)[0].values().round(1).ravel())
```

Run this part with pandas 2, which Falak uses too. With pandas 3, Darts 0.48.1
stops a backtest on daily data with a `TypeError`.

In Falak:

```python
from sklearn.linear_model import LinearRegression

from falak_ml import forecast

exact = dict(windows=(), ewm=(), calendar=False, scale=False)
models = {
    "weekly": forecast.model("seasonal", period=7),
    "lags": forecast.regression(LinearRegression(), lags=(1, 7, 14), **exact),
}
past = forecast.backtest(
    "examples/daily.csv", models, horizon=7, windows=6, step=7
)
print(forecast.scores(past)[["model", "mae"]].round(2))
future = forecast.predict(
    "examples/daily.csv", {"lags": models["lags"]}, horizon=7
)
print(future["prediction"].head(7).round(1).tolist())
```

```text
    model   mae
0  weekly  4.36
1    lags  3.51
[74.2, 74.3, 71.6, 72.0, 76.4, 92.7, 84.5]
```

Darts prints the same errors and the same week. The largest difference between
the two libraries over all 182 forecasts is below 0.000001. What changed:

- **One table** replaces the `TimeSeries` objects. Its columns are `unique_id`
  (which series), `ds` (the date) and `y` (the value). To slice, shift or stack
  series, see [the table of operations](migration.md#find-a-darts-timeseries-operation).
- **Lags are positive.** A lag is an earlier value used as input.
  `lags=(1, 7)` means yesterday and a week ago.
- **`exact` switches off extra inputs.** By default Falak also gives a
  regression the weekday, averages of recent days and scaling per series.
  They often help. Keep `exact` when you want the numbers of Darts.
- **`backtest` trains one regression on all series** at each date. Darts does
  that only with `apply_globally=True`.

## Find your model

The second column holds a model. Put it where `model` stands here, and import
only what your line uses:

```python
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from statsforecast import models as sf
from xgboost import XGBRegressor

sales = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
net = dict(context=28, block_size=7, epochs=2)  # a quick try-out
model = forecast.model("drift")
week = forecast.predict(sales, {"mine": model}, horizon=7)
```

"Same numbers" means that we ran both libraries on this table and the
forecasts agree to at least six digits. "Similar" means other code for the
same method. Its error was within 6% of Darts on three monthly series.

### Baselines, smoothing and ARIMA

| Darts | Falak model | Good to know |
| --- | --- | --- |
| `NaiveDrift()` | `forecast.model("drift")` | Same numbers |
| `NaiveMean()` | `forecast.model("mean")` | Same numbers |
| `NaiveMovingAverage(7)` | `forecast.model("moving_average", window=7)` | Same numbers |
| `NaiveSeasonal(K=7)` | `forecast.model("seasonal", period=7)` | Same numbers |
| `GlobalNaiveAggregate(14, 7)` | `forecast.aggregate_baseline(14, block=7, align_end=True)` | Same numbers |
| `GlobalNaiveDrift(14, 7)` | `forecast.rolling_drift(14, block=7, align_end=True)` | Same numbers |
| `GlobalNaiveSeasonal(14, 1)` | `forecast.model("seasonal", period=14)` | Same numbers |
| `ARIMA(1, 1, 1)` | `forecast.model("state_space_arima", order=(1, 1, 1))` | Same numbers. Needs `diagnostics`. For chosen lags write `order=([1, 12], 1, 0)`. The name `arima` needs no extra but estimates in another way. |
| `VARIMA(1, 1, 0)` | `forecast.model("state_space_varima", order=(1, 1, 0))` | Same numbers. Needs `diagnostics`. |
| `ExponentialSmoothing()` | `forecast.model("ets", code="AAA", period=7)` | Similar. Avoid `holt_winters`: its smoothing rates are fixed, not fitted. |
| `Theta()` | `forecast.model("four_theta", period=7, normalize=False)` | Similar |
| `FourTheta()` | `forecast.model("four_theta", period=7)` | Similar |
| `FFT()` | `forecast.model("fft", harmonics=5, required_matches="auto")` | Similar. Darts keeps 10 frequencies, which are 5 pairs. |
| `KalmanForecaster(dim_x=2)` | `forecast.n4sid(order=2, block_rows=10, center=False)` | Similar when you [fit each series alone](n4sid.md#fit-each-series-on-its-own). Avoid `kalman`: it is another model. |
| `Croston()` | `forecast.model("croston")` | Same numbers. Also `croston_sba`, `tsb` and `croston_optimized`. |
| `Prophet()` | `forecast.model("prophet")` | Same numbers. Needs `prophet`. |
| `MultivariateModel(NaiveDrift())` | `forecast.model("drift")` | No wrapper needed. These models fit each series alone. |

The names to avoid are weaker. On the three monthly series the error of
`kalman` was 2.2 times that of Darts and that of `holt_winters` 1.6 times.

### Models from StatsForecast

Both libraries call the StatsForecast package, so you get the same numbers.
Needs `statsforecast`. Falak's own versions work without it but can differ, see
[automatic smoothing](statistical.md#automatic-smoothing).

| Darts | Falak model | Own version |
| --- | --- | --- |
| `AutoARIMA(season_length=7)` | `forecast.statsforecast_model(sf.AutoARIMA(season_length=7))` | `auto_arima` |
| `AutoETS(season_length=7)` | `forecast.statsforecast_model(sf.AutoETS(season_length=7))` | `auto_ets` |
| `AutoCES(season_length=7)` | `forecast.statsforecast_model(sf.AutoCES(season_length=7))` | `auto_ces` |
| `AutoTheta(season_length=7)` | `forecast.statsforecast_model(sf.AutoTheta(season_length=7))` | `auto_theta` |
| `AutoMFLES(test_size=7)` | `forecast.statsforecast_model(sf.AutoMFLES(test_size=7, season_length=7))` | `auto_mfles` |
| `AutoTBATS(season_length=7)` | `forecast.statsforecast_model(sf.AutoTBATS(season_length=7))` | `tbats` |
| `TBATS(season_length=7)` | `forecast.statsforecast_model(sf.TBATS(season_length=7))` | `tbats` |
| `StatsForecastModel(sf.MSTL(7))` | `forecast.statsforecast_model(sf.MSTL(season_length=7))` | None |

### Regression and trees

All rows give the same numbers. Write the lags from the longest to the
shortest, or the trees split ties in another order. `pooled` installs
LightGBM. Install `xgboost` and `catboost` with pip.

| Darts with `lags=[-7, -1]` | Falak model |
| --- | --- |
| `LinearRegressionModel` | `forecast.regression(LinearRegression(), lags=(7, 1), **exact)` |
| `SKLearnModel(model=Ridge())`, once `RegressionModel` | `forecast.regression(Ridge(), lags=(7, 1), **exact)` |
| `RandomForestModel`, once `RandomForest` | `forecast.regression(RandomForestRegressor(random_state=0), lags=(7, 1), **exact)` |
| `LightGBMModel` | `forecast.regression(LGBMRegressor(verbose=-1), lags=(7, 1), **exact)` |
| `XGBModel` | `forecast.regression(XGBRegressor(), lags=(7, 1), **exact)` |
| `CatBoostModel` | `forecast.regression(make_pipeline("passthrough", CatBoostRegressor(verbose=0, allow_writing_files=False)), lags=(7, 1), **exact)` |

### Neural networks and pretrained models

Neural networks need PyTorch, see [how to install it](neural.md). `context` is
`input_chunk_length` and `block_size` is `output_chunk_length`. **The default
sizes differ.** `nbeats` starts with 14,000 weights, `NBEATSModel` with 6.2
million. So name the sizes that you use today. Pretrained models download their
weights at the first forecast. Each has its own extra, named in its
[guide](forecast-catalog.md#pretrained-models).

| Darts | Falak model | Good to know |
| --- | --- | --- |
| `NLinearModel` | `forecast.neural("nlinear", **net, const_init=True)` | Same network |
| `DLinearModel` | `forecast.neural("dlinear", **net, const_init=True, kernel_size=25)` | Same network |
| `NBEATSModel` | `forecast.neural("nbeats", **net)` | Same network at the same sizes |
| `NHiTSModel` | `forecast.neural("nhits", **net)` | Same network at the same sizes |
| `TiDEModel` | `forecast.neural("tide", **net, tide={})` | Same network, but only with `tide={}` |
| `TSMixerModel` | `forecast.neural("tsmixer", **net, conditional=True, normalize_before=False)` | Same network, but only with both options |
| `RNNModel(model="LSTM")` | `forecast.neural("deepar", **net)` | Same network. It always learns a range. The other cells are `ar_gru` and `ar_rnn`. |
| `BlockRNNModel(model="LSTM")` | `forecast.neural("lstm", **net)` | Similar, with another last layer. Also `gru` and `rnn`. |
| `TCNModel` | `forecast.neural("tcn", **net)` | Similar network |
| `TransformerModel` | `forecast.neural("transformer", **net)` | Similar network |
| `TFTModel` | `forecast.neural("tft", **net, likelihood="quantile")` | Similar network |
| `NeuralForecastModel("TiDE")` | `forecast.neuralforecast_model("TiDE", input_size=28, max_steps=5)` | Needs `neuralforecast`. Trains again for each forecast. |
| `Chronos2Model` | `forecast.chronos_model("amazon/chronos-2")` | Same weights |
| `TimesFM2p5Model` | `forecast.timesfm_model()` | Same weights |
| `TimesFM3Model` | `forecast.timesfm3_model(acknowledge_license=True)` | Same weights |
| `TiRexModel` | `forecast.tirex_model(acknowledge_license=True)` | Same weights |
| `TiRex2Model` | `forecast.tirex2_model()` | Same weights |
| `T0Model` | `forecast.t0_model()` | Same weights |
| `PatchTSTFMModel` | `forecast.patchtstfm_model()` | Same weights |

### Ensembles, ranges, classes and filters

These are calls, not models. They use:

```python
levels = dict(period=7, quantiles=(0.1, 0.9))
bands = {"weekly": forecast.baseline_quantiles("seasonal_naive", **levels)}
rising = sales.assign(y=(sales.groupby("unique_id")["y"].diff() > 0) * 1)
wide = sales.pivot(index="ds", columns="unique_id", values="y")
```

| Darts | Falak code | Good to know |
| --- | --- | --- |
| `NaiveEnsembleModel`, `EnsembleModel` | `forecast.run(sales, models, horizon=7, windows=1, level=None).future.query("model == 'ensemble'")` | The plain average |
| `RegressionEnsembleModel` | `forecast.stack(forecast.run(sales, models, horizon=7, windows=8), by=("unique_id",)).future` | `by` learns one correction per series. |
| `ConformalNaiveModel` | `forecast.run(sales, models, horizon=7, windows=10, level=0.8).future` | `lower` and `upper` come from past errors. |
| `ConformalQRModel` | `forecast.conformalized_quantiles(forecast.probabilistic(sales, bands, horizon=7, windows=8), forecast.probabilistic(sales, bands, horizon=7), level=0.8)` | |
| `SKLearnClassifierModel` | `forecast.predict_proba(rising, {"mine": LogisticRegression()}, classes=(0, 1), horizon=7)` | The chance of each class |
| `LightGBMClassifierModel`, `XGBClassifierModel`, `CatBoostClassifierModel` | `forecast.predict_proba(rising, {"mine": LGBMClassifier(verbose=-1)}, classes=(0, 1), horizon=7)` | Or `XGBClassifier()`, `CatBoostClassifier()` |
| `MovingAverageFilter(5)` | `forecast.moving_average_filter(wide, window=5, centered=True).mean` | Same numbers |
| `GaussianProcessFilter` | `forecast.gaussian_process_filter(wide).mean` | Doesn't tune the kernel. Pass a fitted one. |
| `KalmanFilter` | [Kalman filter guide](kalman.md) | You describe the system. A fitted `n4sid` can't filter yet. |

## Find your option

These rows use:

```python
data = sales.assign(
    promo=(sales["ds"].dt.day_of_week == 4) * 1.0,  # known in advance
    known_at="2024-12-01",  # the day the promotions were planned
    visitors=sales["y"] * 2.0,  # known only for past days
    region=sales["unique_id"],  # the same on every row of a series
    weight=1.0 + sales.groupby("unique_id").cumcount(),
)
plan = forecast.fit_regression(sales, horizon=7).make_future_dataframe()
plan["promo"] = (plan["ds"].dt.day_of_week == 4) * 1.0
plan["known_at"] = "2024-12-01"
```

| Darts | Falak code | Good to know |
| --- | --- | --- |
| `lags=14` | `forecast.regression(lags=range(1, 15), **exact)` | |
| `output_chunk_length=7` for trees | `forecast.regression(strategy="direct")` | One model per day ahead, like `multi_models=True`. The first days also learn from the newest rows, which Darts leaves out. |
| `multi_models=False` | `forecast.regression(lags=(7, 13), **exact)` | Add `output_chunk_length - 1` to each lag. Here 1 and 7 became 7 and 13. |
| `output_chunk_shift=2` | `forecast.fit_regression(sales, forecast.regression(strategy="direct"), horizon=5, output_chunk_shift=2).predict()` | |
| `future_covariates` | `forecast.fit_regression(data, horizon=7, known=["promo"]).predict(future=plan)` | `known_at` says when each value became known. |
| `past_covariates` | `forecast.fit_regression(data, forecast.regression(strategy="direct"), horizon=7, past=["visitors"]).predict()` | |
| `lags_past_covariates=[-1, -3]` | `forecast.covariate_regression(data[["unique_id", "ds", "visitors"]], **forecast.lag_options([-1, -7], past=["visitors"], lags_past_covariates=[-1, -3])).predict(sales, horizon=7)` | Also `lags_future_covariates` |
| static covariates | `forecast.fit_regression(data, horizon=7, categorical=["region"]).predict()` | `static=` takes numbers. |
| `add_encoders` | `forecast.SequentialEncoder(cyclic=("month",), calendar=("dayofweek",)).wrap(forecast.regression(**exact))` | |
| `sample_weight` | `forecast.fit_regression(data, horizon=7, sample_weight="weight").predict()` | The name of a column, not `"linear"` |
| `val_series` for trees | `forecast.fit_boosted_regression(sales, engine="lightgbm", validation_size=14, horizon=7).predict()` | Holds back the last 14 days. |
| `likelihood="quantile"` for trees | `forecast.probabilistic(sales, {"trees": forecast.quantile_regression((0.1, 0.9), lags=(1, 7))}, horizon=7)` | `forecast.poisson_model()` for counts |
| `likelihood=GaussianLikelihood()` | `forecast.neural("nhits", **net, likelihood="gaussian").fit(sales).predict_samples(sales, horizon=7, num_samples=200)` | [16 distributions](neural-likelihoods.md) |
| `n_epochs`, `batch_size`, `lr` | `forecast.neural("nhits", context=28, block_size=7, epochs=100, batch_size=32, learning_rate=0.001)` | These are the defaults of Darts. Falak starts with 20, 64 and 0.003. |
| `pl_trainer_kwargs` | `forecast.neural("nhits", **net, validation_windows=2, patience=1, gradient_clip=0.5, device="cpu")` | Early stopping, clipping and the device are plain options. `devices="all"` uses every GPU. |
| `use_reversible_instance_norm` | `forecast.neural("nhits", **net, use_reversible_instance_norm=True)` | |
| `historical_forecasts(stride=7, train_length=60)` | `forecast.backtest(sales, models, horizon=7, windows=4, step=7, max_history=60)` | All days of each window. For `last_points_only=True` add `.query("horizon == 7")`. |
| `retrain=False` | `forecast.regression_backtest(sales, {"lags": models["lags"]}, horizon=7, windows=6, refit=False).predictions` | `refit=2` trains at every second date. |
| `backtest(metric=mae)` | `forecast.scores(past, by=("horizon",))` | `past` comes from `forecast.backtest`. |
| `gridsearch` | `forecast.tune(sales, models, horizon=7, windows=4, holdout=2).validation` | |
| `residuals` | `forecast.residuals(past).rows` | |
| `ShapExplainer` | `forecast.shap_values(forecast.preprocess_regression(sales).fit(), forecast.preprocess_regression(sales), horizon=1)` | |
| `darts.ad` | `forecast.anomalies(past, model="weekly", as_of="2025-04-07")` | [Anomaly guide](anomalies.md) |

## What Falak can't do today

| Missing in Falak | What to do instead |
| --- | --- |
| Your own network class | Replace the blocks of [the transformer](neural-custom.md), or keep this model in Darts. |
| `RNNModel` with a point loss | `deepar` learns a range. Take its middle. |
| Priors on a distribution (`prior_mu`) | None |
| Dropout with a likelihood, or `use_reversible_instance_norm` with a distribution | Without dropout, `likelihood="quantile"` accepts the norm. |
| Networks in a backtest with `retrain=3` or `output_chunk_shift` | `forecast.backtest` trains at every date. Trees have `refit=3` in `regression_backtest`. |
| One TFT, TiDE or transformer for several targets at once | [`joint_neural`](joint-neural.md) offers `gru`, `lstm`, `rnn`, `mlp`, `tcn`, `dlinear` and `nlinear`. |
| Past covariates for pretrained models | Only values known in advance work, for example `covariates=True` in `chronos_model`. |
| Networks in 64 bits | They train in 32 bits, or in 16 with `mixed_precision=True`. |
