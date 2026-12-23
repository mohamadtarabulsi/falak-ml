# Forecast and validate from Polars

Run `python -m pip install "falak-ml[columnar]"`. Run this example
from the repository root to compare two regressors on three historical
forecast dates, then predict the next three days for each store.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from falak_ml.forecast import polars_run

result = polars_run(
    "examples/daily.csv",
    {"ridge": Ridge(), "forest": RandomForestRegressor(random_state=7)},
    horizon=3,
    windows=3,
    lags=(1, 7),
    rolling=(7,),
    seasonal=((7, 2),),
)
print(result.leaderboard)
print(result.backtest.filter(result.backtest["unique_id"] == "east"))
print(result.future)
```

The inputs can be a CSV or Parquet path, a Polars DataFrame or LazyFrame, or
a [pandas DataFrame](#start-from-a-pandas-table).
Falak selects the required columns before collecting lazy inputs in memory.
Reading, feature engineering, joins and scoring use Polars. Each estimator
receives NumPy arrays. The workflow makes no conversion to pandas.

Each model pools all series. The default is ridge regression. Supply named,
cloneable scikit-learn regressors to compare alternatives. The series ID
identifies rows and is excluded from the predictors. A series can be long
enough to forecast but too short to give a training row. The model then
forecasts it with what it learned from the others, and a warning names it.

Choose a `strategy` for both `fit_polars` and `polars_run`.

| Strategy | What the regressor learns | How later leads use history |
| --- | --- | --- |
| `"direct"` (default) | One model for each lead | Reuse the initial lags and windows. |
| `"stacked"` | One model with lead as an extra feature | Reuse the initial lags and windows. |
| `"recursive"` | One model for the next step | Recompute lags and windows using its own predictions. |

For all three, target-date features in `known` can vary by lead. Numeric
`static` fields such as store size must remain constant per series and
be known before the first forecast. To use store types, promotions or
other labels, list the fields in [`categorical`](polars-categories.md#compare-models-and-deploy-a-blend).
Numeric `past` fields such as foot
traffic use the preceding observation, published with that row's `y`.
They stay fixed across leads, including during recursive prediction.
Use distinct field names, for example
`past=("traffic",), static=("capacity",), known=("promo",)`.
Supply past and static values on all historical rows.

Recursive prediction keeps the latest targets of each series and computes
one new row of features per lead. This holds for lags, rolling and seasonal
windows, also for groups with a `time_agg`. Expanding and exponential windows
continue from the previous lead if all series start on the same date. The
following cases read the retained panel again at every lead, which takes
longer on a panel with many series:

- expanding or exponential windows with unequal starts or together with
  groups
- windows over about a thousand dates or more on a few series, where the
  panel is faster
- expanding quantiles, custom windows and windows with `partition_by`
- groups with `time_agg=None`
- a target that was published after the first forecast was issued

## Try a second promotion plan without refitting

Fit once on past sales. Provide exactly one row per expected series and
future date, including each selected covariate and its publication time.
Both plans below were available before the first forecast date.

```python
from datetime import date

import polars as pl

from falak_ml.forecast import fit_polars, load_polars

history = pl.DataFrame(
    {
        "ds": pl.date_range(date(2025, 1, 1), date(2025, 1, 28), eager=True),
        "y": [40, 47, 51, 45, 56, 70, 65] * 4,
        "promo": [0, 0, 0, 0, 1, 1, 0] * 4,
        "known_at": [date(2024, 12, 20)] * 28,
    }
)
plan = pl.DataFrame(
    {
        "ds": [date(2025, 1, 29), date(2025, 1, 30)],
        "promo": [0, 0],
        "known_at": [date(2025, 1, 25)] * 2,
    }
)
fitted = fit_polars(history, horizon=2, known=("promo",))
print(fitted.predict(plan))
print(fitted.predict(plan.with_columns(promo=pl.lit(1))))
```

Each call uses the same origin until you advance the history.
For `polars_run` with covariates, append the future plan to the input with
null `y`. The final fit is available as `result.fitted`. Call
`result.fitted.predict()` to reuse the supplied plan or pass a replacement.

## Start from a pandas table

Pass a pandas DataFrame wherever these functions take a Polars table. The
results are Polars tables. Call `.to_pandas()` on them to go back.

```python
import pandas as pd

visits = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=28),
        "y": [40, 47, 51, 45, 56, 70, 65] * 4,
    }
)
model = fit_polars(visits, horizon=2, lags=(6, 7))  # The same weekdays.
forecasts = model.predict().to_pandas()
print(forecasts[["ds", "prediction"]].round(1))
```

```text
          ds  prediction
0 2025-01-29        40.0
1 2025-01-30        47.0
```

Falak copies the columns that it needs, so later edits to your table leave the
model unchanged. NaN and `pd.NA` count as missing. Text and category IDs work
alike. Dates with a time zone become UTC. If yours are calendar days, drop the
zone first with `visits["ds"].dt.tz_localize(None)`.

The index is not read. If it holds `ds` or `unique_id`, pass
`visits.reset_index()`. If it holds dates without that name, pass
`visits.rename_axis("ds").reset_index()`.

## Advance history without refitting

After observing 49 sales on January 29, update the same fitted model.
Shift the plan to cover January 30 and 31. This example also restores
the earlier history to reproduce the January 29 forecast.

```python
original = fitted.predict(plan)
checkpoint = fitted.checkpoint()
arrival = plan.head(1).select("ds").with_columns(y=pl.lit(49))
fitted.update(arrival)
next_plan = plan.with_columns(ds=pl.col("ds") + pl.duration(days=1))
print(fitted.predict(next_plan))

fitted.resume(checkpoint)
assert fitted.predict(plan).equals(original)
```

Both `update` and `resume` change the fitted object in place. Supply every
series for the same consecutive dates starting at the current origin.
Include `y`, the selected past and static fields, and `available_at` for
delayed releases. Pass a fresh future plan to `predict` if using `known`.
To train new model weights, call `fit_polars` again with the full history.

A checkpoint stores raw observations and release times for lag and window
features. Set [`keep_last_n`](polars-retention.md) to cap retained rows after fitting.
Use `checkpoint.write_parquet("tail.parquet")` and
`fitted.resume("tail.parquet")` with the same model and unmodified data.

For offline use call `fitted.save("model.falak")` and reload with
`restored = load_polars("model.falak")`. The archive contains
prediction weights, transform settings, history and any attached plan.
Call `restored.predict(plan)` or `restored.update(arrival)` as before.
Its forecasts equal those of the model you saved, to the last digit.
Supported estimators include Ridge, RandomForest and ExtraTrees regressors.
Files are unencrypted. Keep them private. Checksums detect corruption only.

## Forecast on integer periods

Use a positive integer `freq` when the clock measures steps, such as
machine cycles or batch numbers. Here batches are recorded every two
cycles. The forecast covers the next three recorded cycles.

```python
cycles = history.select("y").with_columns(ds=pl.int_range(-56, 0, 2))
batch_model = fit_polars(cycles, freq=2, horizon=3)
assert batch_model.predict()["ds"].to_list() == [0, 2, 4]
```

Both `polars_run` and `fit_polars` use signed 64-bit integers for
`ds`, `available_at` and `known_at` in this mode. Integer strings from CSV
are accepted. The grid and forecast dates must fit within this range.
Release times can fall between observations. A label published at cycle
−1 is available for a forecast issued at cycle 0. One published at cycle
0 is too late. Lags, horizon and backtest spacing count observations.

## Compose lag features

To predict from historical changes, use `Combine` with a binary operator.
For example, compare the last observation with its value seven periods
earlier. This model also includes the mean of the previous three values
in the same seasonal phase as lag 1, a running mean and an exponentially
weighted mean.

```python
import operator

from falak_ml.forecast import lag_transforms as lt

prices = pl.DataFrame({"ds": range(60), "y": [i % 17 + 1 for i in range(60)]})
changes = fit_polars(
    prices,
    freq=1,
    horizon=3,
    lags=(1,),
    expanding=True,
    ewm=0.3,
    lag_transforms={
        1: [
            lt.Combine(lt.Lag(1), lt.Lag(8), operator.sub),
            lt.SeasonalRollingMean(7, 3),
        ]
    },
)
print(changes.feature_names)
print(changes.predict())
```

`lag_transforms` accepts the same [transform objects](lags.md)
as `lag_features`. Each key sets the first lag in periods. The general
`offset` option affects rolling, seasonal, expanding and weighted features
outside this mapping. Every contributor must be released before the
forecast origin, including in windows with a relaxed `min_samples`.

## Share demand signals within stores

Use `group_lag_transforms` to include features of a group total alongside
each product's own lags. Omit `groupby` to pool all series together.

```python
sales = pl.DataFrame(
    {
        "ds": list(range(5)) * 2,
        "unique_id": ["tea"] * 5 + ["coffee"] * 5,
        "store": ["east"] * 10,
        "y": [6, 4, 8, 7, 9, 3, 5, 3, 8, 2],
    }
)
products = fit_polars(
    sales,
    horizon=1,
    freq=1,
    lags=(1,),
    group_lag_transforms={1: [lt.RollingMean(2)]},
    groupby=["store"],
    time_agg="sum",
)
print(products.predict())
```

Each group key must be a constant string or integer per series. Keep group
keys separate from numeric predictors. The model aggregates members with
history on that date before it applies lag transforms. Choose `sum`, `mean`,
`min`, `max` or `count`. The aggregate becomes available when the last
contributing member publishes its value. Recursive forecasts use the
predictions from all members to update group features together.

## Calendar and publication rules

- Supply a regular `ds` calendar, finite numeric `y` and optional `unique_id`.
  Numbers can be integers, floats, Decimals or text.
  Series can start on different dates. Each needs an unbroken history
  through the same final date. A series that starts late is left out of the
  windows before it has enough history for the lags, and a warning says how
  many windows that is. If it is too short for the final forecast as well,
  comparisons go on without it and name it. `fit_polars` stops unless you
  pass `short="skip"`. IDs become strings. Rows can come in any
  order. The order never changes a forecast.
  CSV input preserves leading zeros. Only future rows can have null targets.
- For dates, use Polars Date, Datetime or ISO dates and timestamps. Outputs use UTC
  timestamps without a timezone at nanosecond resolution. The default
  frequency is daily. Set `freq` to a fixed duration in `D`, `h`, `min`, `s`,
  `ms`, `us` or `ns`, optionally preceded by a positive integer such as
  `15min`. See [calendar offsets](polars-calendar.md) for business days,
  weekly anchors and month, quarter or year boundaries. Align dates in UTC.
  Days that start at local midnight stop being regular in UTC when clocks
  change, so drop their time zone first, in each date column, with
  `pl.col("ds").dt.replace_time_zone(None)`.
- The origin is the first target timestamp. A label must have
  `available_at` strictly before the fit origin to train a model. This
  column defaults to `ds`. A lag or window also needs every contributing
  label released before the specific historical origin it describes.
  Recursive forecasts never unlock observations published after issuance.
- Each numeric covariate in `known` shares the row's `known_at` timestamp.
  It must precede the simulated origin for its lead. Incomplete training
  examples are skipped. A missing or late predictor needed for a forecast
  raises an error. Choose older lags or increase the window `offset` if
  publication is delayed.
- `rolling=(7,)` uses the previous seven periods. `seasonal=((7, 2),)`
  uses lags 7 and 14. The default window statistics are mean and sample
  standard deviation. Optional `quantiles=(0.25, 0.75)` are historical
  window features. See [Polars features](columnar.md) for feature details.

## Interpret the backtest

The last window ends at the final observed target. Earlier windows move
back by `step` periods, defaulting to `horizon`. By default each origin refits
on eligible history. Overlapping windows score each prediction separately.
Backtest actuals still unpublished at the final forecast origin appear as
null and contribute to no score.

The leaderboard reports the number of scored predictions (`n`), MAE and
RMSE in target units, and WAPE as the sum of absolute errors divided by the
sum of absolute actuals. WAPE is null when that denominator is zero.
Scores are null for a model with no released actuals. Choose a model based on
these scores and the cost of each kind of forecast error.

## Control history and refitting

Use `max_history` in `fit_polars` or `polars_run` to restrict training and
all lag features to a fixed number of periods before each origin. An
unpublished observation occupies its original period and cannot be used
until it arrives. Expanding statistics and exponential means restart at
the beginning of the retained history. Include enough periods for both
the longest lag and the longest forecast lead.

```python
weekly = polars_run(
    "examples/daily.csv",
    horizon=3,
    windows=10,
    step=1,
    refit=7,
    max_history=28,
)
print(weekly.leaderboard)
```

With daily origins, `refit=7` fits at the first historical origin and
every seventh origin thereafter. Use `refit=False` to fit just once during
validation. In both cases, lags and covariates advance at each origin.
The final model for future forecasts always gets a fresh fit. Updating
that fitted model advances the history limit while keeping weights fixed.

## Calibrate prediction intervals

Set `level` for a symmetric prediction interval on each backtest and future
row. This example requests 90% coverage using at most 12 recent errors
for each series, model and lead.

```python
calibrated = polars_run(
    "examples/daily.csv",
    horizon=3,
    windows=15,
    step=1,
    level=0.9,
    calibration_window=12,
)
print(calibrated.future.select("unique_id", "ds", "lower", "prediction", "upper"))
print(calibrated.leaderboard)
```

At each origin, only earlier released absolute errors count. Ties in
release time are ordered by origin. Omit `calibration_window` to keep
all eligible errors. For `n_calibration` eligible errors, the radius
is the error at rank `ceil((n_calibration + 1) * level)`, counting
from one. The bounds stay null until this rank exists, so a 90%
interval needs at least nine errors. Delayed releases and overlapping
windows can increase the number of backtest windows needed.

`n_intervals` counts scored rows with both bounds. `coverage` gives the
fraction of those rows inside the bounds, including endpoints.
`mean_width` is in target units. Time dependence or changing conditions
can make coverage differ from the requested level. Check coverage on
recent periods. Direct calls to `fitted.predict()` return point forecasts.

## Forecast selected dates

Use `horizon=[1, 7]` for the next day and one week ahead. The largest
lead sets the default spacing for historical origins. Validation, scores
and calibration use only the requested dates.

```python
from falak_ml.forecast import fit_polars

weekly = fit_polars("examples/daily.csv", horizon=[1, 7])
print(weekly.make_future_dataframe())
print(weekly.predict())
```

Direct and stacked models train only on selected leads unless differencing
requires intermediate forecasts. Recursive models always compute each step.
For a separate plan, join known values and `known_at` onto the exact keys
in `make_future_dataframe()`. This includes intermediate dates only when
recursive feedback or differencing requires them. When appending rows to
the training panel, keep its calendar complete through the last lead.

## Forecast a subset or a new series

`subset` keeps the selected histories and filters any stored future plan.
`transfer` starts fresh histories for previously unseen IDs. Both reuse
the same trained estimators. Each returned model can advance independently
with `update` or `resume`.

```python
import polars as pl

sales = pl.read_csv("examples/daily.csv")
east = weekly.subset(["east"])
print(east.predict())

# Replay a second store's observations under a new ID for this example.
history = sales.filter(pl.col("unique_id") == "west").with_columns(
    unique_id=pl.lit("north")
)
north = weekly.transfer(history)
print(north.predict())
```

Supply complete observations for each new series, including any past,
static and group columns. Include `available_at` for delayed labels.
The first new forecast date must lie on the original calendar, at or
after the source model's current origin. Historical known covariates
are unnecessary for transfer. Supply a fresh future plan to `predict`
when the source model uses known covariates.

For group lags, select all members of each retained group. Global lags
require all IDs. Transferring a model recomputes group and global
aggregates over the new panel alone. Include all relevant members there.

## Restore forecasts to their original units

Both `fit_polars` and `polars_run` can train regressors on transformed
targets. Falak restores predictions before computing intervals and scores.

```python
from falak_ml.forecast import polars_run

changes = polars_run(
    "examples/daily.csv",
    horizon=[1, 7],
    windows=3,
    log1p=True,
    differences=(1, 7),
    scale="robust",
)
print(changes.future)
```

Each series uses only released observations in its history window.
The log step requires values above −1. Differences apply in order, with
one positive lag or a sequence. To undo each difference, the final
lag-length block at that stage must already be available. Scaling uses the
mean and population standard deviation (`True` or `"standard"`), median and
interquartile range (`"robust"`), minimum and range (`"minmax"`) or zero and
the mean absolute value (`"mean_abs"`). A zero spread becomes one. Group
features aggregate the transformed targets.
By default, updates and origins without a refit recompute these statistics
from the retained history. Use `freeze_scale=True` to reuse the fitted scale.

See [Ranking Polars forecasts](polars-ranking.md) for weighted errors,
direction costs and custom model selection.
