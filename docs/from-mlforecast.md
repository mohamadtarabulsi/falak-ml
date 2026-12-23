# Move from MLForecast to Falak

Look up your class or argument and copy the line next to it. The names are
those of MLForecast 1.1.0.

```sh
python -m pip install "falak-ml[forecast,columnar]"
```

Run this from the repository root. `columnar` adds Polars, the table package
that these functions use.

## The same job in both libraries

Two shops, daily sales. Train on lags, a rolling mean and the weekday, after
subtracting last week. Test the last six weeks, then forecast next week. In
MLForecast:

```python
import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import Differences
from sklearn.linear_model import LinearRegression

sales = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
fcst = MLForecast(
    models={"linear": LinearRegression()},
    freq="D",
    lags=[1, 7],
    lag_transforms={1: [RollingMean(14)]},
    date_features=["weekday"],
    target_transforms=[Differences([7])],
)
past = fcst.cross_validation(sales, n_windows=6, step_size=7, h=7)
print(round((past["y"] - past["linear"]).abs().mean(), 2))
week = fcst.fit(sales).predict(7)
print(week["linear"].head(7).astype(float).round(1).tolist())
```

In Falak:

```python
import polars as pl
from sklearn.linear_model import LinearRegression

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt

sales = pl.read_csv("examples/daily.csv", try_parse_dates=True)
models = {"linear": LinearRegression()}
recipe = dict(
    horizon=7,
    freq="D",
    strategy="recursive",
    lags=[1, 7],
    lag_transforms={1: [lt.RollingMean(14)]},
    date_features=["weekday"],
    target_transforms=[("difference", 7)],
)
past = forecast.polars_cv(sales, models, windows=6, step=7, **recipe)
print(round((past["y"] - past["prediction"]).abs().mean(), 2))
week = forecast.fit_polars(sales, models, **recipe).predict()
print(week["prediction"].head(7).round(1).to_list())
```

```text
3.57
[73.6, 74.5, 72.2, 72.1, 76.6, 94.3, 84.3]
```

MLForecast prints the same numbers. The largest difference between the two
libraries over all 98 forecasts is below 0.00001. What changed:

- **`strategy="recursive"` is what MLForecast does.** One model predicts
  tomorrow and feeds the result back in. Without this line Falak trains one
  model per day ahead, like `max_horizon`.
- **The horizon belongs to the fit**, not to `predict`.
- **Columns have fixed names:** `unique_id` (which series), `ds` (the date) and
  `y` (the value). Rename yours first.
- **Results have one row per model.** The columns are `model` and `prediction`.
- **Results are Polars tables.** `.to_pandas()` converts one, and
  `pl.from_pandas(table)` turns your pandas table into a Polars table.

### With inputs known ahead

A promotion on Fridays, planned for the coming week too. In MLForecast:

```python
from mlforecast import MLForecast

sales["promo"] = (sales["ds"].dt.weekday == 4).astype(float)
plan = fcst.make_future_dataframe(7)
plan["promo"] = (plan["ds"].dt.weekday == 4).astype(float)
models = {"linear": LinearRegression()}
fcst = MLForecast(models=models, freq="D", lags=[1, 7])
past = fcst.cross_validation(
    sales, n_windows=6, step_size=7, h=7, static_features=[]
)
week = fcst.fit(sales, static_features=[]).predict(7, X_df=plan)
```

In Falak:

```python
friday = (pl.col("ds").dt.weekday() == 5).cast(pl.Float64)
planned = sales.with_columns(promo=friday)
steps = dict(horizon=7, freq="D", strategy="recursive", lags=[1, 7])
past = forecast.polars_cv(
    planned, models, windows=6, step=7, known=["promo"], **steps
)
promoted = forecast.fit_polars(planned, models, known=["promo"], **steps)
plan = promoted.make_future_dataframe().with_columns(promo=friday)
week = promoted.predict(plan)
```

## Find your class

Any scikit-learn regressor works in `models`, also LightGBM, XGBoost and
CatBoost. We ran 24 rows of this page in both libraries on the table above. 21
give the same forecasts to at least ten digits. The other three say why they
differ. The rows use these names:

```python
from functools import partial

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import FunctionTransformer, StandardScaler

fit = partial(forecast.fit_polars, sales, models, **recipe)
cv = partial(forecast.polars_cv, sales, models, **recipe)
fitted = fit()
seen = []


def space(trial):
    """One candidate of a search: an estimator and its settings."""
    alpha = trial.suggest_float("alpha", 0.01, 100, log=True)
    return Ridge(alpha), {"lags": [1, 7]}
```

So `fit(lags=[1, 14])` is the call from above with other lags.

### Models, search and ranges

| MLForecast | Falak code | Good to know |
| --- | --- | --- |
| `MLForecast(...).fit(df)` | `fit()` | |
| `LightGBMCV` | `forecast.fit_polars_boosted_cv(sales, windows=2, rounds=20, series_metric="mape", **recipe)` | Same scores with the same LightGBM settings, but the first values differ: `learning_rate` is 0.05 here and 0.1 there. Others go in `params`. Needs `pooled`. |
| `AutoMLForecast` | `forecast.auto_polars(sales, horizon=7, windows=2, strategies=["recursive"])` | Compares six kinds of models. Another search than in MLForecast. |
| `AutoLinearRegression`, `AutoRidge`, `AutoLasso`, `AutoElasticNet`, `AutoRandomForest` | `forecast.auto_polars(sales, horizon=7, windows=2, families=["linear", "ridge", "lasso", "elastic_net"], strategies=["recursive"])` | Also `random_forest` and `extra_trees`. `rounds=5` tries five settings of each. |
| `AutoLightGBM`, `AutoXGBoost`, `AutoCatboost` | `forecast.auto_polars(sales, horizon=7, windows=2, families=["lightgbm"], strategies=["recursive"])` | Also `xgboost` and `catboost` |
| `AutoModel` with your own space | `forecast.tune_polars(sales, suggest={"ridge": space}, trials=5, windows=2, horizon=7, strategy="recursive")` | Needs `platform`, which installs Optuna. |
| `PredictionIntervals(n_windows=6)` | `forecast.calibrate_polars(sales, models, windows=6, level=0.8, **recipe).predict()` | Falak's ranges are wider. On 49 daily and 40 hourly series the 80% range held 86% of the values, against 70% and 78% in MLForecast. |
| `SaveFeatures` | `fitted.predict(before_predict=lambda table: seen.append(table) or table)` | `seen` then holds the inputs of each day. |
| `DistributedMLForecast` | Guides for [Dask](distributed-fit.md), [Ray](ray-pooled.md) and [Spark](spark-pooled.md) | |
| `DaskLGBMForecast`, `RayLGBMForecast`, `SparkLGBMForecast` | [Dask](distributed-lightgbm.md), [Ray](ray-pooled.md), [Spark](spark-pooled.md) | |
| `DaskXGBForecast`, `RayXGBForecast`, `SparkXGBForecast` | [Dask](distributed-xgboost.md), [Ray](ray-xgboost.md), [Spark](spark-xgboost.md) | |
| `TransferConformal` | None | See [the last table](#what-falak-cant-do-today). |

### Lag transforms

The names are the same. They live in `falak_ml.forecast.lag_transforms`.

| MLForecast | Falak code |
| --- | --- |
| `Lag`, `Offset`, `Combine` | `lt.Combine(lt.RollingMean(7), lt.Offset(lt.RollingMean(7), 7), np.subtract)` |
| `RollingMean`, `RollingStd`, `RollingMin`, `RollingMax`, `RollingQuantile` | `fit(lag_transforms={1: [lt.RollingMean(7), lt.RollingStd(7), lt.RollingMin(7), lt.RollingMax(7), lt.RollingQuantile(0.5, 7)]})` |
| `SeasonalRollingMean`, `SeasonalRollingStd`, `SeasonalRollingMin`, `SeasonalRollingMax`, `SeasonalRollingQuantile` | `fit(lag_transforms={1: [lt.SeasonalRollingMean(7, 4), lt.SeasonalRollingStd(7, 4), lt.SeasonalRollingMin(7, 4), lt.SeasonalRollingMax(7, 4), lt.SeasonalRollingQuantile(0.5, 7, 4)]})` |
| `ExpandingMean`, `ExpandingStd`, `ExpandingMin`, `ExpandingMax`, `ExpandingQuantile` | `fit(lag_transforms={1: [lt.ExpandingMean(), lt.ExpandingStd(), lt.ExpandingMin(), lt.ExpandingMax(), lt.ExpandingQuantile(0.5)]})` |
| `ExponentiallyWeightedMean` | `fit(lag_transforms={1: [lt.ExponentiallyWeightedMean(0.3)]})` |
| `RollingMean(7, global_=True)`, also with `groupby` | `fit(group_lag_transforms={1: [lt.RollingMean(7)]}, time_agg=None)` |
| Your own numba function | `fit(lag_transforms={1: [forecast.PolarsWindow("range", 7, np.ptp)]})` |
| `LookupLag` | [Forecast recurring events](lookup.md) |

### Target transforms

| MLForecast | Falak code | Good to know |
| --- | --- | --- |
| `Differences([1, 7])` | `fit(target_transforms=[("difference", 1), ("difference", 7)])` | |
| `LocalStandardScaler()` | `fit(target_transforms=["standard"])` | |
| `LocalMinMaxScaler()` | `fit(target_transforms=["minmax"])` | |
| `LocalRobustScaler("iqr")` | `fit(target_transforms=["robust"])` | `"mad"` is missing. |
| `LocalBoxCox()` | `fit(target_transforms=["boxcox", ("difference", 7)])` | MLForecast allows no power below 0, Falak does. |
| `GlobalSklearnTransformer(...)` | `fit(target_transforms=[FunctionTransformer(np.log1p, np.expm1)])` | |
| `AutoDifferences`, `AutoSeasonalDifferences`, `AutoSeasonalityAndDifferences` | `fit(target_transforms=None, differences="auto", season_length=7)` | Another rule, and one choice for all series. |
| `BaseTargetTransform`, your own | `forecast.transform(forecast.regression(lags=(1, 7)), steps=[StandardScaler()])` | Takes any scikit-learn transformer. Goes into `forecast.fit_regression`, which reads pandas tables. |

## Find your option

These rows also use:

```python
def with_promotions(table):
    """Fridays have a promotion, planned since December."""
    friday = pl.col("ds").dt.weekday() == 5
    return table.with_columns(
        promo=friday.cast(pl.Float64), known_at=pl.date(2024, 12, 1)
    )


data = with_promotions(sales).with_columns(
    size=pl.col("unique_id").replace_strict({"east": 80.0, "west": 120.0}),
    region=pl.col("unique_id"),
    weight=1.0 + pl.col("ds").rank("dense"),
)
plan = with_promotions(fitted.make_future_dataframe())
others = sales.with_columns(pl.col("unique_id") + " two")
newer = fitted.make_future_dataframe(horizon=1).with_columns(y=pl.lit(90.0))
```

| MLForecast | Falak code | Good to know |
| --- | --- | --- |
| `lags=[1, 14]` | `fit(lags=[1, 14])` | |
| `date_features=["dayofweek", "month"]` | `fit(date_features=["dayofweek", "month"])` | Names only. Put your own function of the date in a column and list it in `known`. |
| `max_horizon=7` | `fit(strategy="direct")` | Each model learns from the date of its own day. In MLForecast all learn from the date of the first day. |
| `horizons=[1, 7]` | `fit(strategy="direct", horizon=[1, 7])` | With `Differences`, MLForecast adds back the wrong day here. |
| `predict(h=14)` | `fitted.predict(horizon=14)` | |
| `predict(X_df=plan)` | `forecast.fit_polars(data, models, known=["promo"], **recipe).predict(plan)` | Add a `known_at` column if the values were not planned from the start. See [your data](input.md). |
| `static_features=["size"]` | `forecast.fit_polars(data, models, static=["size"], **recipe).predict()` | Falak uses only the columns that you name. MLForecast takes all others as static. |
| Text columns | `forecast.fit_categorical_polars(data, {"ridge": Ridge()}, static=["region"], categorical=["region"], **recipe).predict()` | One yes or no column per label |
| `weight_col="weight"` | `forecast.fit_polars(data, models, sample_weight="weight", **recipe).predict()` | |
| `predict(ids=["east"])` | `fitted.subset(["east"]).predict()` | |
| `predict(new_df=other)` | `fitted.transfer(others).predict()` | For series that the model hasn't seen. `replace_history` takes a new past of the same series. |
| `cross_validation(n_windows=3, step_size=7, refit=2, input_size=70)` | `cv(windows=3, step=7, refit=2, max_history=70)` | |
| `keep_last_n=40` | `fit(keep_last_n=40).predict()` | |
| `preprocess(df)` | `forecast.preprocess_polars(sales, **recipe).to_frame()` | |
| `fitted=True`, `forecast_fitted_values()` | `fit(fitted=True).fitted_values()` | |
| `models_` | `fitted.estimators` | A dictionary by name and day ahead |
| `after_predict_callback` | `fitted.predict(after_predict=lambda rows: rows.with_columns(pl.col("prediction").clip(0)))` | |
| `make_future_dataframe`, `get_missing_future` | `fitted.make_future_dataframe()` | |
| `transform_exog` | `forecast.transform_exog(data.select("unique_id", "ds", "promo", "known_at").to_pandas(), lags=[1], freq="D")` | |
| `update(df)` | `fit().update(newer).predict()` | |
| `save`, `load` | `forecast.load_polars` | Write with `fitted.save("model.falak")`, read with `forecast.load_polars("model.falak", trusted=True)`. |

## What Falak can't do today

| Missing in Falak | What to do instead |
| --- | --- |
| Series that end on different dates in one `fit_polars` | [`predict_staggered`](staggered.md) with `forecast.regression` |
| Your own function of the date in `date_features` | A column in the table, listed in `known` |
| Your own function over the whole history as a lag transform | `PolarsWindow` for a fixed window. `lt.Combine` joins the built-in expanding ones. |
| `TransferConformal`, ranges for new series | Ranges need past errors of the same series. |
| Equally fast step-by-step forecasts | 48 steps for 500 series take 0.9 seconds here and 0.1 in MLForecast. With `strategy="direct"` they take 0.05. |
