# Train a regressor across many series

Use `regression()` to fit scikit-learn regressors across all the series in
a panel. Each series contributes its own lags and rolling statistics. The
estimator learns shared relationships, such as the effect of a promotion
on daily store sales. Forecasts come back in the original units for each store.

## Compare three strategies on the same dates

Install the forecast extra with `python -m pip install "falak-ml[forecast]"` from
the repository root. This example generates two stores, 120 days of sales
and seven days of scheduled promotions. Replace `data` with your DataFrame
or a CSV path using the same columns.

```python
import numpy as np
import pandas as pd
from sklearn import ensemble

from falak_ml import forecast

rng = np.random.default_rng(42)
day = np.tile(np.arange(127), 2)
promo = (day % 11 == 0).astype(int)
sales = (
    np.repeat([80, 220], 127)
    + 15 * (day % 7 >= 5)
    + 40 * promo
    + rng.normal(0, 4, len(day))
)
data = pd.DataFrame(
    {
        "unique_id": np.repeat(["north", "south"], 127),
        "ds": pd.to_datetime("2025-01-06") + pd.to_timedelta(day, unit="D"),
        "y": np.where(day < 120, sales, np.nan),
        "promo": promo,
        "known_at": "2025-01-01",
    }
)

models = {
    "last_week": forecast.seasonal(7),
    "ridge": forecast.regression(),
    "stacked_ridge": forecast.regression(strategy="stacked"),
    "direct_trees": forecast.regression(
        ensemble.ExtraTreesRegressor(n_estimators=50, random_state=42),
        strategy="direct",
        lags=(1, 7, 14),
        windows=(7, 28),
        ewm=(0.25,),
    ),
}
result = forecast.run(
    data, models, horizon=7, windows=6, freq="D", known=("promo",)
)
print(result.leaderboard[["model", "mae"]])
print(result.future.query("model == 'auto'")[["unique_id", "ds", "prediction"]])
```

Here, the full promotion schedule was available on January 1. For real
data, set `known_at` to the latest time any selected covariate for that row
became available. Falak checks it against each forecast origin. Leave
`known` empty to forecast from target history and calendar features alone.
Use `available_at` to record when each historical target was published.

## Pick a strategy

For a forecast starting Monday, the latest observed value is Sunday's.

| Strategy | Model for Tuesday | Training cost per fold |
| --- | --- | --- |
| `recursive` (default) | Uses Monday's prediction as lag 1. Errors can accumulate. | One fit |
| `direct` | Uses Sunday's observation as lag 1. The two-step model learns to predict Tuesday. | One fit per lead |
| `stacked` | Uses Sunday's observation as lag 1 and the lead number 2. The same model predicts Monday with lead 1. | One fit across all leads |

All three use Tuesday's calendar and scheduled covariates to predict
Tuesday. If the longest lag or window has length L, recursive forecasting
needs at least L + 1 published observations per series. Direct and stacked
forecasts need L + H, where H includes any extra periods needed to bridge
unpublished targets. The first backtest window must satisfy this requirement.

`stacked` stores examples for all leads together, so its training matrix
can use more memory than separate fits. A linear estimator learns a shared
slope for lead time. Try a tree estimator when lag effects vary by lead.
Compare errors by lead before choosing a strategy.

## Work with publication delays

`run` and `predict` check releases at the forecast origin. With a two-day
publication delay, Friday morning's model sees targets through Tuesday.
It trains on this published prefix, predicts Wednesday through Friday and
returns Friday's forecast with `bridge=2`. The first two predictions cover
the unpublished days. Each historical training example uses that same
two-period gap when checking the publication times of its lagged inputs.
An input that arrived too late for that simulated decision excludes the
example from training.

When calling a model directly, plain data frames assume timely inputs.
Pass one timestamp per row in original order in
`history.attrs["forecast_releases"]` for targets and
`frame.attrs["forecast_known_at"]` on history and future for known features.
Each release must precede the first future date. For a publication delay,
set `future.attrs["forecast_origin"]` to the first date after the bridge
in the future grid. The model checks releases against that date instead.

For different start dates, static categories or selected leads such as
`[1, 7, 14]`, use [fit_regression](global.md). It needs a fully published
history. Its historical release checks match those of `run` and `predict`
when the bridge is zero.

## Pass a plain scikit-learn regressor

`run()`, `tune()`, `auto_forecast()` and `Predictor` also take the regressor
itself. `{"ridge": Ridge()}` gives the same forecasts as
`{"ridge": forecast.regression(Ridge())}`, with the default lags, rolling
statistics and calendar features. Write `forecast.regression()` to choose the
features or the strategy. Past-only inputs need this, for example
`forecast.regression(Ridge(), strategy="stacked")`.

```python
from sklearn import linear_model

plain = forecast.run(
    data,
    {"ridge": linear_model.Ridge(), "forest": ensemble.RandomForestRegressor(20)},
    horizon=7,
    windows=2,
    known=("promo",),
)
print(plain.leaderboard[["model", "mae"]])
```

Pass an object, not the class: `Ridge()`, not `Ridge`. Define your own
regressor as `class Mine(base.RegressorMixin, base.BaseEstimator)`, in this
order, with `base` from `sklearn`. Its `__init__` stores each setting unchanged
under its own name, since Falak trains a fresh copy for every window.

## Create your own features

```python
def sales_range(values):
    """Returns the maximum minus minimum for each store."""
    return np.ptp(values, axis=1)


custom = forecast.regression(
    transforms={14: sales_range},
    scale=False,
    calendar=False,
)
future = forecast.predict(
    data, {"range_model": custom}, horizon=7, known=("promo",)
)
print(future.head())
```

Each transform receives a copy of the past window with shape
`(number_of_series, window_length)`, ordered oldest to newest. Return a
finite number per series as a one-dimensional array. Keep the function
stateless and use only the supplied values.

| Option | Default | Features |
| --- | --- | --- |
| `lags` | `(1, 2, 7)` | Latest value, previous value and value seven observations back |
| `windows` | `(7,)` | Trailing mean and population standard deviation |
| `ewm` | `(0.3,)` | Exponential mean seeded by the first observation, with weight 0.3 on each new value |
| `calendar` | `True` | Sine and cosine of time of day, day of week and position in year, plus weekend flag |
| `scale` | `True` | Center and scale each target using its own released history before building lag, rolling and custom features |

Lags and windows count back in time, so write them as positive numbers:
`lags=[1, 12]` for two values, or `lags=range(1, 13)` for the last twelve.
Pass `()` to disable a feature family. Keep at least one history feature.
Set `scale_inputs` when [inputs run at different levels](input-levels.md).
Use `scale=False` for transforms that need original units or estimators that
require nonnegative targets. Constant series use a divisor of one.

The default estimator is a pipeline with `StandardScaler` and `Ridge`.
When supplying an estimator, pass a scikit-learn regressor instance or a
pipeline ending in one. Each fit starts from a fresh clone. Put any learned
feature preprocessing in the pipeline so it is fitted on the training rows
of each fold.

A weekly pattern that repeats exactly has the same seven-day average every
day. `StandardScaler` would divide its rounding errors by themselves. So a
lag, rolling or `ewm` column counts as constant if all its training values
lie within 1% of the target's standard deviation. Your own inputs and
`transforms` always keep their values.

## Fill blanks and encode labels in each fold

Inputs can hold blanks and words. A blank cell in a past row takes the value
before it in its series, and a warning counts those rows. A column of words
becomes one input per word, such as `offer=sale`, with 1 where the word stands
and 0 elsewhere. This works with `backtest`, `run`, `predict`,
`fit_regression` and `Predictor`.

```python
from sklearn.linear_model import Ridge

shop = data.drop(columns="promo").assign(
    temp=np.where(day % 9 == 4, np.nan, 15 + 8 * np.sin(day / 58)),
    offer=np.where(day % 11 == 0, "sale", "none"),
)
shop.loc[shop["y"].isna(), "temp"] = 15.0  # the plan can't have blanks
simple = forecast.regression(Ridge(), lags=(1, 7, 14), windows=(), ewm=())
scores = forecast.backtest(
    shop, {"weather": simple}, horizon=7, windows=6, known=("temp", "offer")
)
print((scores["prediction"] - scores["actual"]).abs().mean().round(1))
```

- **Blanks in the plan stop the forecast.** No one but you can say what the
  temperature or the price will be. See [missing inputs](missing-inputs.md) for
  a second model that does without.
- **A new word in the plan counts as none of the known ones**, with a warning.
- **A column that mixes numbers and words stops the forecast**, because it is
  usually a typing mistake. So does a column with more than 50 words.

To fill or encode in your own way, write a number that never occurs and let a
scikit-learn pipeline learn what to do with it. Each fold then uses the mean
and the labels of its own training rows.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

shop["temp"] = shop["temp"].where(day % 9 != 4, -999)
shop["offer"] = shop["offer"].map({"none": 0, "sale": 1})

lags = (1, 7, 14)
temp = make_pipeline(SimpleImputer(missing_values=-999), StandardScaler())
inputs = ColumnTransformer(
    [
        ("temp", temp, [len(lags)]),
        ("offer", OneHotEncoder(handle_unknown="ignore"), [len(lags) + 1]),
    ],
    remainder="passthrough",
)
weather = forecast.regression(
    make_pipeline(inputs, Ridge()), lags=lags, windows=(), ewm=(),
    calendar=False,
)
scores = forecast.backtest(
    shop, {"weather": weather}, horizon=7, windows=6, known=("temp", "offer")
)
print((scores["prediction"] - scores["actual"]).abs().mean().round(1))
prepared = forecast.preprocess_regression(
    shop.dropna(subset="y"), weather, horizon=7, known=["temp", "offer"]
)
print(prepared.feature_names)
```

```text
5.5
('lag1', 'lag7', 'lag14', 'known_temp', 'known_offer')
```

The estimator gets its columns by position, in the order of `feature_names`:
history features, then the `known` inputs as you listed them, then the
calendar. A tree model can read -999 as it is.
