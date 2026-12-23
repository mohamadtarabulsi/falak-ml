# Move from AutoGluon to Falak

Look up your model or argument and copy the line next to it. The names are
those of AutoGluon 1.6.4, first for `TimeSeriesPredictor`, then for
[`TabularPredictor`](#tables-without-dates).

```sh
python -m pip install "falak-ml[forecast,statsforecast]" "lightgbm>=4.6,<5"
```

Run this from the repository root. `statsforecast` adds the library that
AutoGluon uses for ETS, ARIMA and Theta. Neural networks need `neural` as well.

## The same job in both libraries

Two shops, daily sales. Compare three models on the last six weeks, mix them and
forecast next week. In AutoGluon:

```python
import pandas as pd
from autogluon.timeseries import TimeSeriesPredictor

sales = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
sales = sales.rename(columns={"unique_id": "item_id", "ds": "timestamp"})
predictor = TimeSeriesPredictor(
    prediction_length=7, target="y", eval_metric="MAE", freq="D"
)
models = {"Naive": {}, "SeasonalNaive": {}, "AutoETS": {}}
predictor.fit(sales, hyperparameters=models, num_val_windows=6)
print(predictor.leaderboard()[["model", "score_val"]].round(2))
week = predictor.predict(sales)
print(week["mean"].head(7).round(1).tolist())
```

In Falak:

```python
from statsforecast import models as sf

from falak_ml import forecast

ets = sf.AutoETS(season_length=7, model="ZZZ", damped=False)
models = {
    "last": forecast.model("naive"),
    "weekly": forecast.model("seasonal", period=7),
    "ets": forecast.statsforecast_model(ets),
}
predictor = forecast.Predictor(horizon=7, metric="mae")
predictor.fit("examples/daily.csv", models, windows=6, ensemble_size=100)
print(predictor.leaderboard()[["model", "mae"]].round(2))
week = predictor.predict()
print(week["prediction"].head(7).round(1).tolist())
```

```text
      model   mae
0  ensemble  3.33
1       ets  3.41
2    weekly  4.36
3      last  9.57
[71.6, 75.4, 74.9, 73.4, 77.8, 91.9, 84.2]
```

AutoGluon prints the same numbers, with a minus sign before each score. The
mix, called `WeightedEnsemble` there, has the same weights too. What changed:

- **Columns have fixed names:** `unique_id` (which series), `ds` (the date) and
  `y` (the value). `forecast.read_data` renames yours.
- **Models are objects that you name yourself**, not strings with settings.
  Without `models` or `preset`, Falak picks a small set.
- **Say how long a season is.** AutoGluon derives it from the dates. Write
  `period=7` for days in a week, 24 for hours in a day, 12 for months.
- **Choose the metric.** AutoGluon ranks by the error of its ranges (WQL).
  Falak ranks by a mix of size and direction errors unless you pass `metric`.
- **RMSE differs a little.** AutoGluon averages it over the windows, Falak
  takes all forecasts at once. MAE is the same.

## Find your model

The rows use these names:

```python
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from falak_ml.forecast.masked_tabular import masked_tabular
from falak_ml.forecast.npts_quantiles import npts_quantiles

sales = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
levels = (0.1, 0.5, 0.9)
trees = LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1)
```

We ran the models of the next two tables in both libraries on the sales above.
All but NPTS give the same forecasts to within 0.00001. Ranges are equal too,
except for the two Theta models, AutoCES, ADIDA and IMAPA, where they differ by
up to 2%, and NPTS.

### Simple rules and rare sales

A model gives one number per day, ranges give one number per level. Compare
models with `Predictor(7).fit` and ranges with `Predictor(7).fit_quantiles`.

| AutoGluon | Falak model | Falak ranges |
| --- | --- | --- |
| `Zero` | `forecast.model("zero")` | None |
| `Naive` | `forecast.model("naive")` | `forecast.baseline_quantiles("naive", quantiles=levels)` |
| `SeasonalNaive` | `forecast.model("seasonal", period=7)` | `forecast.baseline_quantiles("seasonal_naive", period=7, quantiles=levels)` |
| `Average` | `forecast.model("mean")` | `forecast.baseline_quantiles("average", quantiles=levels)` |
| `SeasonalAverage` | `forecast.model("seasonal_mean", period=7)` | `forecast.baseline_quantiles("seasonal_average", period=7, quantiles=levels)` |
| `Croston` | `forecast.model("croston_sba")` | `forecast.intermittent_quantiles("croston_sba", quantiles=levels)` |
| `ADIDA` | `forecast.statsforecast_model(sf.ADIDA())` | `forecast.intermittent_quantiles("adida", quantiles=levels)` |
| `IMAPA` | `forecast.statsforecast_model(sf.IMAPA())` | `forecast.intermittent_quantiles("imapa", quantiles=levels)` |
| `NPTS` | `forecast.model("npts", period=7, decay=1 / 97)` | `npts_quantiles(period=7, decay=1 / 97, quantiles=levels)` |

NPTS weighs past days by age. For AutoGluon's weights set `decay` to 1 divided
by the number of days plus the horizon minus 1, here 91 + 7 - 1. Falak
computes the result, AutoGluon draws 100 random samples.

### Models from StatsForecast

AutoGluon runs the models of the StatsForecast library. So does this adapter.
For ranges write `statsforecast_quantiles(..., quantiles=levels)` instead of
`statsforecast_model(...)`. Falak's own `holt_winters` is a weaker stand-in for
ETS, because its smoothing rates are fixed.

| AutoGluon | Falak model | Good to know |
| --- | --- | --- |
| `ETS`, `AutoETS` | `forecast.statsforecast_model(sf.AutoETS(season_length=7, model="ZZZ", damped=False))` | Both names run the same search in AutoGluon 1.6.4. |
| `ARIMA` | `forecast.statsforecast_model(sf.ARIMA(order=(1, 1, 1), season_length=7))` | |
| `AutoARIMA` | `forecast.statsforecast_model(sf.AutoARIMA(season_length=7, approximation=True))` | |
| `Theta` | `forecast.statsforecast_model(sf.Theta(season_length=7))` | |
| `DynamicOptimizedTheta` | `forecast.statsforecast_model(sf.DynamicOptimizedTheta(season_length=7))` | |
| `AutoCES` | `forecast.statsforecast_model(sf.AutoCES(season_length=7))` | |

### Trees, networks and pretrained models

These are the closest calls, not copies. Compare them on your own data.

| AutoGluon | Falak model | Good to know |
| --- | --- | --- |
| `RecursiveTabular` | `forecast.transform(forecast.regression(trees, lags=[1, 2, 3, 7, 14]), differences=7, scale=True)` | One model feeds its result back in. |
| `DirectTabular` | `masked_tabular(trees, lags=[1, 2, 3, 7, 14])` | One model for all days ahead |
| `PerStepTabular` | `forecast.regression(trees, lags=[1, 2, 3, 7, 14], strategy="direct")` | One model per day ahead |
| `SimpleFeedForward` | `forecast.neural("simple_feedforward", block_size=7, hidden_size=128)` | AutoGluon's size 20 counts per day ahead. |
| `DLinear` | `forecast.neural("dlinear", block_size=7)` | |
| `DeepAR` | `forecast.neural("deepar", hidden_size=40, num_layers=2)` | No lags of the season as inputs |
| `PatchTST` | `forecast.neural("patchtst", block_size=7, hidden_size=32, num_attention_heads=4)` | |
| `TemporalFusionTransformer` | `forecast.neural("tft", block_size=7, hidden_size=32, num_attention_heads=4)` | |
| `TiDE` | `forecast.neural("tide", block_size=7, hidden_size=64)` | |
| `WaveNet` | `forecast.neural("wavenet", block_size=7, hidden_size=24)` | |
| `Chronos2` | `forecast.chronos_model("amazon/chronos-2", covariates=True, cross_learning=True)` | The same weights as `autogluon/chronos-2` |
| `Chronos` | `forecast.chronos_model("amazon/chronos-bolt-small")` | |
| `Toto` | `forecast.toto1_model("Datadog/Toto-Open-Base-1.0")` | |
| `Toto2` | `forecast.toto_model("Datadog/Toto-2.0-22m")` | |

### Mixes and presets

| AutoGluon | Falak code | Good to know |
| --- | --- | --- |
| `WeightedEnsemble`, `GreedyEnsemble` | `fit(ensemble_size=100)` | Falak stops after 10 steps unless you say so. |
| `SimpleAverageEnsemble`, `PerformanceWeightedEnsemble` | `fit(weights={"weekly": 0.5, "linear": 0.5})` | Write the weights yourself. |
| `PerItemGreedyEnsemble` | `forecast.blend(run, by=("unique_id",), metric="mae")` | One mix per series |
| `LinearStackerEnsemble` | `forecast.quantile_ensemble(past, future, by=())` | One weight per model for all levels |
| `TabularEnsemble` | `forecast.quantile_ensemble(past, future, by=(), method="pooled")` | The model that mixes is fixed. |
| `PerQuantileTabularEnsemble` | `forecast.quantile_ensemble(past, future, method="boosted")` | The model that mixes is fixed. |
| `MedianEnsemble` | None | Take the median of `fitted.predict(model=name)` over the names in `fitted.leaderboard()`. |
| `medium_quality`, `high_quality`, `best_quality` | `forecast.Predictor(7).fit(train, preset="medium_quality")` | The same three names, but without networks and pretrained models. `preset="high_quality", pretrained=True` adds Chronos-3, which is closest to `high_quality` in AutoGluon. |
| `chronos2`, `chronos2_small`, `bolt_tiny`, `bolt_mini`, `bolt_small`, `bolt_base` | [Chronos](chronos.md) | `forecast.chronos_model()` is `chronos2_small`, and `forecast.chronos_model("amazon/chronos-bolt-tiny")` is `bolt_tiny`. |
| `chronos2_ensemble`, `experimental_quality` | None | [Train the model further](adapt.md) and pass both versions in `models`. |

**`best` means something else.** In AutoGluon it is short for `best_quality`.
In Falak `best` also downloads a pretrained model, Chronos-3. See
[all presets](predictor.md#choose-a-training-preset).

## Find your option

These rows and the mixes above also use:

```python
from sklearn.linear_model import LinearRegression

data = sales.assign(
    promo=(sales["ds"].dt.day_of_week == 4) * 1.0,  # Fridays
    known_at=pd.Timestamp("2024-12-01"),  # when promo was planned
    visits=2.0 * sales["y"],
    region=sales["unique_id"],
)
last_week = data["ds"] > "2025-03-30"
train, later = data[~last_week], data[last_week]
others = sales.assign(unique_id=sales["unique_id"] + " two")
quick = {
    "weekly": forecast.model("seasonal", period=7),
    "linear": forecast.regression(
        LinearRegression(), lags=(1, 7), strategy="direct"
    ),
}


def fit(**options):
    """Fits both models on all days but the last seven."""
    return forecast.Predictor(7, metric="mae").fit(train, quick, **options)


ranges = {
    name: forecast.baseline_quantiles(name, quantiles=levels)
    for name in ("naive", "average")
}
run = forecast.run(train, quick, horizon=7, windows=4)
past = forecast.probabilistic(train, ranges, horizon=7, windows=4)
future = forecast.probabilistic(train, ranges, horizon=7)
fitted = fit()
```

### Arguments

| AutoGluon | Falak code | Good to know |
| --- | --- | --- |
| `target`, `id_column`, `timestamp_column` | `forecast.read_data(sales.rename(columns={"y": "units"}), columns={"units": "y"})` | |
| `freq` | `forecast.Predictor.from_history(sales, 7)` | Finds it from the dates. `Predictor(7)` takes days, `Predictor(24, freq="h")` hours. |
| `eval_metric="MASE"` | `forecast.Predictor(7, metric="mase", metric_period=7).fit(train, quick)` | Also `mae`, `rmse`, `wape`, `mape`, `smape`, `rmsse`, `rmsle` or your own function |
| `eval_metric="WQL"`, `"SQL"` | `forecast.Predictor(7).fit_quantiles(train, ranges, quantiles=levels)` | WQL only |
| `quantile_levels` | `fit(calibration_windows=2).predict_quantiles(quantiles=levels)` | Falak learns the ranges from the errors of extra past weeks. |
| `known_covariates_names=["promo"]` | `forecast.Predictor(7, known=["promo"]).fit(train, quick).predict(later.drop(columns="y"))` | A `known_at` column, when each value became known, is optional. Words and blank cells work too. |
| Past covariates | `forecast.Predictor(7, past=["visits"]).fit(train, quick).predict()` | Falak ignores columns that you don't name. |
| Static features | `forecast.Predictor(7, categorical=["region"]).fit(train, quick).predict()` | Repeat the value on each row. Numbers go in `static`. |
| `hyperparameters={"Naive": {}}` | `forecast.Predictor(7).fit(train, {"last": forecast.model("naive")})` | Your own names, any number of versions of a model |
| `excluded_model_types` | `forecast.Predictor(7).fit(train, preset="fast", exclude=["naive"])` | |
| `hyperparameter_tune_kwargs` | `forecast.tune_predictor(train, forecast.Predictor(7), preset="fast", trials=3)` | Needs `platform`, which installs Optuna. |
| `time_limit=60` | `fit(time_limit=60)` | Checked between models. A model that has started runs to its end. |
| `num_val_windows=2`, `val_step_size=1` | `fit(windows=2, step=1)` | Also `"auto"` and `(3, 2)`. The default is 3 windows, in AutoGluon 1. |
| `refit_every_n_windows=2` | `fit(validation_refit=2)` | `False` trains once, `"auto"` chooses. |
| `tuning_data` | `fit(tuning_data=later)` | Only the rows after the training data |
| `enable_ensemble=False` | `fit(ensemble_size=1)` | Keeps the best model only |
| `skip_model_selection=True` | `forecast.Predictor(7).fit_single(train, quick["linear"])` | |

### Methods

| AutoGluon | Falak code | Good to know |
| --- | --- | --- |
| `predict(train)` | `fitted.predict()` | Remembers the training data |
| `predict(train, model="SeasonalNaive")` | `fitted.predict(model="weekly")` | |
| `predict(longer_history)` | `fit().update(later).predict()` | Pass the new rows only. |
| `predict(new_series)` | `fitted.transfer(others).predict()` | |
| `leaderboard()` | `fitted.leaderboard()` | Errors, so lower is better |
| `leaderboard(test)` | `forecast.predictor_leaderboard(fitted, later)` | |
| `evaluate(test)` | `fitted.evaluate(later)` | |
| `feature_importance(test)` | `forecast.Predictor(7, known=["promo"]).fit(train, quick).feature_importance(later)` | |
| `backtest_predictions()` | `fitted.validation_predictions()` | |
| `backtest_predictions(test)` | `forecast.replay_predictor(fitted, later)` | |
| `refit_full()` | `fit().update(later).refit_full()` | `fit` has trained on all rows already, so call it after new rows. |
| `persist()` | None needed | Models stay in memory. |
| `plot()` | `forecast.plot_forecast(train, fitted.predict())` | Needs `diagnostics`. |
| `save()`, `load(path)` | `forecast.Predictor.load` | Write with `fitted.save("sales.falak")`, read with `forecast.Predictor.load("sales.falak")`. |

## Tables without dates

`TabularPredictor` predicts a column from the other columns. In Falak this is
[`TablePredictor`](tables.md).

```python
import numpy as np

from falak_ml.tables import TablePredictor

random = np.random.default_rng(0)
people = pd.DataFrame(
    {"calls": random.poisson(2, 200), "months": random.integers(1, 48, 200)}
)
stays = 12 * people["calls"] < people["months"]
people["left"] = np.where(stays, "no", "yes")
gbm = LGBMClassifier(verbose=-1)
table = TablePredictor("left").fit(people, {"gbm": gbm})
```

| AutoGluon | Falak code | Good to know |
| --- | --- | --- |
| `TabularPredictor("left").fit(people)` | `TablePredictor("left").fit(people, preset="fast")` | The default, `balanced`, adds LightGBM, CatBoost and XGBoost if installed. |
| `presets="extreme_quality"` | `TablePredictor("left").fit(people, preset="fast")` | Write `preset="best"`. It adds pretrained models too, but other ones. |
| `hyperparameters={"GBM": {}}` | `TablePredictor("left").fit(people, {"gbm": gbm})` | Any scikit-learn model |
| `eval_metric` | `TablePredictor("left", metric="roc_auc")` | Also `log_loss`, `accuracy`, `balanced_accuracy` or your own function. For numbers `rmse` and `mae` |
| `sample_weight="trust"` | `TablePredictor("left", sample_weight="trust").fit(people.assign(trust=1.0), {"gbm": gbm})` | Counts in training. Scores count every row once. |
| `groups` | `TablePredictor("left", group="months").fit(people, {"gbm": gbm})` | |
| `num_bag_folds=8`, `time_limit=60` | `TablePredictor("left").fit(people, {"gbm": gbm}, folds=8, time_limit=60)` | |
| `predict`, `predict_proba` | `table.predict_chances(people)` | `table.predict(people)` gives the likeliest answer. |
| `problem_type="quantile"` | `TablePredictor("months").fit(people, {"gbm": trees}).predict_range(people)` | One range of the same width for all rows |
| `predict(people, model="LightGBM")` | `table.predict(people, model="gbm")` | Fit with `keep="all"` to keep the models outside the mix. |
| `leaderboard()` | `table.leaderboard()` | Scores on held-out rows |
| `leaderboard(test)` | `table.leaderboard(people)` | The models that were kept |
| `feature_importance(test)` | `table.importance(people)` | |
| `predict_oof()` | `table.held_out_predictions()` | |
| `evaluate(test)` | `table.evaluate(people)` | All scores of the task |

## What Falak can't do today

| Missing in Falak | What to do instead |
| --- | --- |
| Gaps in the sales themselves | Pass `max_gap=5` to `Predictor`. |
| Series that end on different dates in `Predictor` | [`StaggeredPredictor`](staggered-predictor.md) |
| Ranking a quality preset by its ranges | `fit_quantiles` with models that give ranges |
| Progress messages during `fit` | None |
| Stopping a model that takes too long | `time_limit` only keeps the next one from starting. |
| Tables: a second layer of models | One layer is mixed. |
| Tables: tuning | Pass a search from scikit-learn as a model. |

If you pass an argument, method or preset of AutoGluon to `Predictor` or
`TablePredictor`, the error says what to write instead.
