# Train, compare and reuse a forecast

[Install the forecasting extra](install.md). Supply `forecast.Predictor` with
`unique_id`, `ds` and `y` in a pandas DataFrame, CSV or
[Parquet file](input.md#parquet-arrow-and-polars) (extra `columnar`). Start dates
may vary. Use a shared frequency and end date. If some series stopped for good,
set [`keep_ended`](ended-series.md). For series that report on different dates,
see [StaggeredPredictor](staggered-predictor.md). [`Predictor.from_history`](predictor-history.md#discover-historical-inputs)
infers the calendar and discovers historical inputs. New
products with a few rows need [`min_history`](short-items.md#compare-models-when-some-series-are-short). For sequence models,
see [Compare a GRU with ridge](predictor-neural.md).
For a fixed issue date with pending observations, see
[`fit_delayed`](forecast-panel.md#save-a-fit-when-recent-labels-are-pending).

## Fit once and inspect the results

Reserve the last seven days for evaluation. Choose the blend on earlier data.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(120)
history = pd.DataFrame({
    "unique_id": "orders",
    "ds": pd.date_range("2025-01-01", periods=len(days)),
    "y": 30 + days / 8 + 9 * np.sin(2 * np.pi * days / 7),
})
train, test = history.iloc[:-7], history.iloc[-7:]
predictor = forecast.Predictor(
    horizon=7, freq="D", metric="mae", direction_penalty=2
).fit(train, windows=4)

print(predictor.leaderboard())
print(predictor.fit_summary())
print(predictor.weights)
print(predictor.predict())
print(predictor.evaluate(test))
```

This run adds two units of absolute error for each wrong direction.
The default `metric="balanced"` uses the [joint ranking](ranking.md).
`fit_summary()` shows estimators, strategies, blend
weights and seconds spent on validation, calibration and final fitting. These
measurements describe the original search and survive saving and loading.
They exclude shared preparation and blending. Blank times mark unmeasured
stages, including those in older archives.
`evaluate(test)` scores the next horizon and leaves the predictor unchanged.
Rows with a blank `y` do not count. A warning says how many there are, and
the column `n` counts the scored rows of each model.
Call `validation_predictions()` to inspect individual predictions and targets.

### Read the ensemble's score with care

With an integer window count, `leaderboard()` describes the windows used
for selection. The ensemble is scored on the windows that chose its weights,
so it looks better there than it will later. On 60 small made-up panels it
led the best single model by 5.9%, and by 1.7% on the next horizon. For an
honest number, do one of these.

- Pass `windows=(3, 2)` to learn the blend on three earlier origins and
  report only its scores on two later ones. See
  [staged validation](predictor-stages.md).
- Keep later data apart and [compare all models on it](predictor-replay.md)
  with `forecast.predictor_leaderboard(predictor, test)`.

The blend is a vote. Falak adds the model that lowers the loss most, up to
`ensemble_size=10` times, and a model can get several votes. Pass
`ensemble_size=1` to `fit` for a single model or a larger number for finer
weights. On 24 blends for four data sets, 100 votes gave the same later error
as 10 within the noise (0.15% less, standard error 0.18%). More votes take
longer to count, above all with `metric="mase"`.

### See which models are tied

`predictor.leaderboard(brief=True)` keeps the loss that ranks the models and
adds two columns. `status` is `tied` when the past dates cannot tell a model
from the best one with 95% confidence, and `worse` when they can. All series
on one date count as one observation, because they share the same shocks. With
fewer than 8 dates it says `too_few`, so use more `windows`. `total_bias` is
the sum of all errors divided by the sum of all outcomes. A value of -0.03
means the forecasts are 3% too low in total, which matters when you order
stock for many products. When models are tied, take the simpler or faster one.

### Read why a mix was chosen, or set your own

`print(predictor.choice)` says in a sentence or two why these weights were
deployed. For example, "Kept chronos. On 5 past dates that did not shape the
choice, the error of a blend of chronos (60%) and theta (40%) was 0.8% lower.
That is not clear enough to switch." The object also holds the number of dates,
the gain and the confidence. `fit_quantiles` returns the same `choice`.

To decide yourself, pass the weights. Falak still scores every candidate on past
dates, so you can see what your mix costs or saves.

```python
mine = forecast.Predictor(horizon=7, metric="mae").fit(
    train,
    {"weekly": forecast.seasonal(7), "ridge": forecast.regression()},
    weights={"weekly": 0.3, "ridge": 0.7},
)
print(mine.choice)
print(mine.leaderboard()[["model", "mae"]])
```

### Change the default candidates

By default Falak blends ridge, extra trees, the last known value and the value
one season earlier. It weighs them by their out-of-sample predictions, then
refits on all training rows. The season follows from `freq`, such as 24 hours
for `"h"` or 12 months for `"MS"`. Ridge and extra trees learn from recent
values and from those near the same time a day, a week or a year ago, as far as
half of the history reaches. With inputs in `known`, they use fewer of them. They
also learn from the value one season earlier if the first validation date has
two full seasons before it. On hourly series of the M4 competition, this cut the mean scaled
error of 48-hour forecasts from 4.8 to 1.3.

Inputs that run at [different levels](input-levels.md) in each series are
scaled for you, and training warns about inputs that
[already contain the answer](input-leaks.md).
[Check that a model beats no change](no-change.md) before you rely on it. Use
`predict(model="ridge")` to forecast with one candidate or
`get_model("ridge")` for a copy of its fitted model.

`models=` maps names to recipes, functions or
[plain scikit-learn regressors](regression.md#pass-a-plain-scikit-learn-regressor)
such as `{"forest": RandomForestRegressor()}`.

[Choose an error metric](predictor-objectives.md) to rank and blend with
MAE, RMSE, sMAPE or WAPE. Each supports direction as a priority or a cost.

## Fit a model you have already chosen

Use `fit_single` to skip the search. This fits one pooled ridge regression
on the released history and evaluates it on the seven days set aside above.

```python
chosen = forecast.Predictor(7).fit_single(
    train, forecast.regression(), name="ridge"
)
print(chosen.predict())
print(chosen.evaluate(test))
print(chosen.fit_summary())
```

Since no candidates competed, `leaderboard()` and `validation_predictions()`
are empty. The summary shows the final training time and leaves the
validation time blank. To produce intervals, pass `calibration_windows=10`
to `fit_single`. Each window adds a forecast of a separate seven-day block
before the final fit. Those errors calibrate uncertainty without using
the test week. `StaggeredPredictor.fit_single` offers the same choice
when series end on different dates.

## Choose a training preset

Both predictors check the available history at each validation origin.
Use the same options for `candidates` and `fit` to preview the comparison.

```python
plan = forecast.Predictor(horizon=7, freq="D")
options = dict(preset="fast", windows=4, exclude=["naive"])
print(list(plan.candidates(train, **options)))
plan.fit(train, **options)
```

| Preset | Candidates when the data supports them |
| --- | --- |
| `fast` | Last value, seasonal repeat and ridge |
| `balanced` | Fast plus automatic Theta, extra trees and histogram boosting |
| `comprehensive` | Balanced plus gradient boosting, random forest and a separate ridge model per lead |
| `neural` | Balanced plus DLinear and GRU, each trained for ten epochs with PyTorch |
| `medium_quality` | Fast plus ETS, Theta, extra trees, histogram boosting and direct ridge |
| `high_quality` | Medium with automatic ETS, dynamic optimized Theta and direct histogram boosting. Weekly data adds two tree models with a calendar |
| `best_quality` | High with automatic validation windows and refit spacing |
| `pretrained_fast`, `pretrained` | [Chronos-3](predictor-quality.md#start-with-a-pretrained-model) mini or small, last value and seasonal repeat |
| `pretrained_ensemble` | High plus Chronos-3 small, the same as `high_quality` with `pretrained=True` |
| `best` | Best quality plus the largest Chronos-3 your machine can run well |

See [quality presets](predictor-quality.md) for eligibility and costs.
The neural preset excludes lead-specific inputs. To customize a preset,
edit the returned mapping and pass `models=` in place of `preset=`.
Both accept `exclude`. Falak checks names before training, even when
a staggered group has already dropped an ineligible candidate.

### Series that keep growing

A pooled model such as ridge or extra trees learns the value itself. That pulls
every forecast toward the past average, which suits steady demand and fails for
a series that keeps growing. So with the default candidates, Falak also lets
each pooled model learn the change since the value one season earlier, or since
the last value for data without a season. It tries that on the first validation date and, if the loss is lower there, on every date. The
change is used only when it lowers the loss by at least 3% over all dates.
If a [time limit](#set-a-time-limit) ends this trial, the model keeps the value.
`fit_summary()` then names the model with "on changes".

```python
growing = pd.DataFrame({
    "ds": pd.date_range("2020-01-01", periods=60, freq="MS"),
    "y": [100 + 5 * month + 8 * (month % 12 == 11) for month in range(60)],
})
yearly = forecast.Predictor(horizon=6, freq="MS").fit(growing)
print(yearly.fit_summary()[["model", "estimator"]])
```

On 14 public data sets with four samples each, the default blend had 22% less
error on yearly series, 11% on quarterly, 3% on weekly and 1% on daily ones.
Monthly series changed by less than 1%. The other nine sets had no gain on past
dates, so Falak kept the usual target and the forecasts did not change. The
extra trials make training take up to twice as long.

Presets don't make this choice. Their pooled models always learn the change,
apart from `direct_hist_boosting`, which keeps the value for demand around a
steady level. A change over a whole season needs no calendar. Weekly data
changes from one week to the next, so there `high_quality` also tries
`extra_trees_calendar` and `hist_boosting_calendar`, which know the time of the
year. Past dates decide whether they join the blend. With inputs in `known`, all of them learn the value, because a
promotion explains how much is sold and not the change since a week with another
promotion. Models that you pass yourself learn the value itself. So do default
models compared with a single window or with separate
[blend stages](predictor-stages.md). To train your own model on changes from one step to the next, wrap it in
[`transform(model, differences=(1,))`](transforms.md).

## Handle a failed candidate

By default a model error stops training. The last line of the error names the
model and the start of the window that it was forecasting, for example
`Model 'mine', window starting 2025-04-09 00:00:00`. For the fit on all
history it says `final fit`. Code that catches the error finds this line in
`error.__notes__`.

Pass `on_error="skip"` to `fit()` to continue if a candidate fails during
validation. This covers any error, including the error types of other
libraries, and output that can't be used: missing or infinite values, a wrong
number of rows, a wrong shape or a single number. Nothing is dropped silently.
Use `predictor.failed_models()` to see the model name, stage, exception type
and message. The stage is `fit` or `predict` for a regressor, `forecast` for a
forecasting function and `transform` for a function passed in `transforms=`.
Staggered runs also identify the issue date and target count.
The saved predictor retains up to 512 characters per error message.
Review these messages before sharing the archive.

Failed attempts use time from the search budget. Only candidates that
complete validation enter the leaderboard and ensemble. A model without a
weight in the ensemble that fails later, in a calibration window or its fit on
all history, is dropped too. Its stage is `refit`, and it stays in the
leaderboard because its validation was complete. Training still stops if no
candidate succeeds, a check of the shared data fails, the metric or a setting
raises an error, or a model with a weight fails during calibration or the
final fit. A predictor that was fitted before then keeps its last state.
If no candidate succeeds, the error lists each one with its reason.

## Set a time limit

`fit(..., time_limit=60)` aims to end after about 60 seconds. Candidates run in
order until the time is over. The one that is still running is dropped and
listed in `failed_models()`. The forecasts equal those of a fit with only the
finished candidates. `search_report` counts them.

The first candidate always finishes, however long it takes, so put a quick one
first when you pass `models`. Falak looks at the clock between fits, so one long
fit can still end late. Reading and checking the data comes on top.

Part of the time is kept back for calibration and the final fit. It is estimated
from the time that the finished candidates took.

## Choose how often to retrain

Pass `validation_refit=3` to `Predictor.fit()` or
`StaggeredPredictor.fit()` to train pooled regressions and neural models
at the first validation date and every third date after that. Set it to
`False` to train once for validation or `True` to retrain at each date.
Use `"auto"` for an interval equal to the rounded square root of the
number of validation dates. The default `"preset"` selects `"auto"` for
`best_quality` and `best`, `True` otherwise. For a standalone
`backtest_staggered()`, use `refit=` with an integer or boolean.

Between fits, each prediction still uses the latest released observations
and the features known at that date. If a new category or release delay
would require a different model, rerun with retraining at every date.
Local recipes run separately at each origin. Calibration windows and the
final fit on all history always train independently of this schedule.

## Choose forecast dates

See [Choose validation dates](predictor-validation.md) for a separate
`tuning_data` table or automatic window counts.

Use `cutoffs` in place of `windows` and `step` to evaluate specific dates.
Each date is the **first forecast timestamp** in UTC. Training stops before
that date. The entire forecast horizon must fit before the first window
reserved for calibration.

```python
selected = forecast.Predictor(7).fit(
    train,
    cutoffs=["2025-02-15", "2025-03-01"],
    calibration_windows=4,
)
print(selected.leaderboard())

schedule = pd.DataFrame(
    {"unique_id": ["orders"], "origin": ["2025-03-01"]}
)
result = forecast.backtest_staggered(
    train, horizon=7, cutoffs=schedule
)
print(result)
```

A list uses the same dates for every series. For different schedules,
pass a table with one row per series and forecast date. Include every
series in the input, with sufficient history and a full horizon for
each date. See [staggered forecasts](staggered.md) for release times.

## Give near-term forecasts more weight

For a weekly plan that locks after five days, put three times as much
weight on tomorrow as on day three. Keep all seven predictions so you
can still inspect the weekend.

```python
priority = forecast.Predictor(
    horizon=7,
    freq="D",
    horizon_weight=(3, 2, 1, 1, 1, 0, 0),
    metric="balanced",
).fit(train, windows=4)
print(priority.leaderboard())
assert len(priority.predict()) == 7
```

Each entry applies to one step from the forecast origin. Use nonnegative
weights with at least one positive entry. Zero excludes a step from
ranking and evaluation. Its error still counts toward the running totals of
later steps in `metric="wcd"` and in
[your own function](predictor-objectives.md#rank-models-by-your-own-cost).
The worst-step error in the balanced score still uses the maximum over all
included steps. Saved predictors retain these
priorities. You can pass the same weights to `auto_forecast`, `tune`,
`rank` and `scores`.

## Calibrate quantiles and asymmetric intervals

To compare native quantiles, simulations and calibrated point forecasts
in a single competition, see [Predictor.fit_quantiles](predictor-quantiles.md).
The example below calibrates a point portfolio after model selection.

Reserve nine more seven-day blocks at the end of `train`. The earlier
windows choose the blend. All outcomes used for that choice must be
available before the first calibration forecast. Falak freezes the votes,
refits each candidate at each calibration origin with the data released
by then, and records errors for both the candidates and their blend.
Finally it refits each candidate on all of `train`. Keep `test` separate
to assess the resulting forecasts.

```python
bands = forecast.Predictor(7).fit(
    train,
    models={"ridge": forecast.regression()},
    windows=2,
    calibration_windows=9,
)
print(bands.calibration_predictions().head())
print(bands.predict_quantiles(quantiles=(0.1, 0.5, 0.9)))
print(bands.predict_intervals(level=0.6, lower_tail=0.25))
print(bands.evaluate_quantiles(test))
print(bands.evaluate_intervals(test, level=0.6, lower_tail=0.25))
```

Here the interval targets 60% coverage. A quarter of the 40% miss budget
falls below the lower bound, leaving 30% above the upper bound. Bounds
add signed errors (`actual - prediction`) to the point forecast. Each
model draws on its own errors. The default `model="ensemble"` uses the
blend's errors. Evaluation reports all models.

By default, all series share their errors in units of the size that is usual
for each, so a shop that sells 10 a day and one that sells 10,000 both get a
range that fits. Recent errors count most, each step ahead has its own
width, and even two calibration windows are enough for any level. See the
[method](algorithms.md#how-wide-is-a-range). On 17 public datasets with four
models each, 80% ranges held 79% to 80% of the outcomes with four or eight
windows, and 95% ranges held 93% to 95%. Treat the level as approximate,
above all after a sudden change. A single series gets somewhat wider ranges
than it needs.

For exact ranks of the raw errors, choose groups with `by`. Each prediction
includes `n_calibration`, the number of errors in its group. With K
calibration windows, S series and H forecast steps, the counts are

| Grouping | Errors per group |
| --- | --- |
| `by="scaled"` (default) | K × S × H |
| `by=("horizon",)` | K × S |
| `by=("unique_id",)` | K × H |
| `by=("horizon", "unique_id")` | K |
| `by=()` | K × S × H |

For n raw errors, Falak rounds the one-based rank `(n + 1) × q` down for
lower bounds and up for upper bounds. Standalone quantiles round down
below the median and up from the median. A rank outside 1 through n
raises an error. An equal-tail 80% interval needs at least 9 errors
per group, and 90% needs 19. Add windows or pool comparable groups
to get enough observations. These groups combine errors on their original
scales, so use them for series of similar size. Correlated series and changing conditions can cause coverage
to differ from the target. Check coverage and width on fresh data.

## Save and advance

```python
with TemporaryDirectory() as directory:
    path = Path(directory) / "orders.fv"
    predictor.save(path)
    restored = forecast.Predictor.load(path)

pd.testing.assert_frame_equal(restored.predict(), predictor.predict())
restored.update(test)
print(restored.make_future_dataframe())
print(restored.predict())
restored.refit_full()
print(restored.predict())
```

`update` ingests adjacent observed rows from every series. By default it
updates the lag context while keeping the fitted coefficients and trees.
`update(test, refit=True)` also retrains all candidates. The original
validation results, votes and calibration errors stay fixed in both cases.

Recipes per series such as ETS and [your own functions](predictor-local.md)
have no coefficients to keep. They fit again at every `predict` on the rows
stored by then.

To repeat selection and calibration after new data arrives, run `fit` on
the enlarged training history.
For a late series, a new one or a corrected value see
[late, new and corrected data](predictor-panel.md#late-new-and-corrected-data).

`update` takes only the new rows. If you receive the whole table every time,
call `restored.predict_panel(table)` instead. The forecasts are the same and
the predictor stays as it was.

A saved predictor contains **the training history**, validation and calibration
rows, model settings and the fitted models. Treat the file with the same care as your
source data. Models that Falak knows how to rebuild are stored as numbers and
settings. A predictor with [any other model](persistence.md#save-any-model) is stored
as Python objects and loads with `trusted=True`. Save and load with the same
package versions.

## Measure what a fitted model uses

A retailer has next week's promotion calendar in hand. How much does the
forecast depend on matching each promotion to its actual day? Reserve one
observed horizon, shuffle the announced calendar and compare the resulting
error with the original error. The model coefficients and ensemble votes
stay fixed.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=120)
promo = np.random.default_rng(4).integers(0, 2, size=len(dates))
orders = pd.DataFrame(
    {
        "unique_id": "store",
        "ds": dates,
        "promo": promo,
        "known_at": dates - pd.Timedelta(10, "D"),
        "y": 50 + 20 * promo + np.sin(np.arange(len(dates))),
    }
)
store = forecast.Predictor(7, known=["promo"], metric="mae").fit(
    orders.iloc[:-7], windows=3
)
report = store.feature_importance(orders.iloc[-7:], repeats=10, seed=3)
print(report[["feature", "baseline", "perturbed", "importance", "stddev"]])
```

For large panels, [sample series and limit the number of shuffles](predictor-importance.md).

Here a positive importance of five means the shuffled calendar increased
mean absolute error by five orders per day. **Negative importance** means
the changed inputs improved forecasts on this horizon. A noisy feature,
a change in customer behavior or chance can all produce that result.
Check other origins before dropping an input. Shuffling can break
correlations among inputs, so the difference cannot establish causation.

- Pass `model="ridge"` for a named candidate and `features=["promo"]` for
  a subset. The default tests each declared covariate with the ensemble.
- Like `evaluate`, this takes the rows of the next horizon and leaves out
  those with a blank `y`. Targets enter scoring only. Known features shuffle across series and
  dates where the lead permits the feature. Each eligible row must have
  been published strictly before the forecast origin.
- Past features shuffle their last released observations across series.
  Static features shuffle once per series, moving each category's entire
  encoding together. A single series has no other series to swap with.
- `method="replacement"` runs once. It substitutes the historical median
  for each numeric known or past feature. Static replacements use the
  median or most common category across series, with ties resolved in
  fitted category order.
- `n_values` counts eligible inputs and `stddev` measures variability
  across shuffles. Importance uses the primary loss from `evaluate`.
  For direction-first ranking that is the miss rate, excluding tiebreaks.
  Balanced and direction-penalized rankings use the combined loss.

To choose new weights on fresh validation windows and optionally renew
intervals, see [Refresh a predictor](predictor-refresh.md).

## Forecast new series without retraining

A retailer can apply the selected ensemble to a new shop with its own
sales history. Each model keeps its fitted coefficients and builds lag
and scaling state for the new shop. The original predictor remains usable.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast


def sales(name, offset):
    day = np.arange(60)
    return pd.DataFrame({
        "unique_id": name,
        "ds": pd.date_range("2025-01-01", periods=len(day)),
        "y": offset + day / 10 + np.sin(day),
    })


stores = pd.concat([sales("a", 10), sales("b", 12)], ignore_index=True)
source = forecast.Predictor(2).fit(
    stores,
    models={"ridge": forecast.regression()},
    windows=2,
    calibration_windows=5,
)
branch = source.transfer(sales("new", 11))
print(branch.predict())

pooled = source.transfer(sales("new", 11), use_source_calibration=True)
print(pooled.predict_intervals())
```

- Supply previously unseen IDs at the fitted frequency with enough
  observations for all lags. Series can start on different dates. Their
  common end must be at least as recent as the source panel's end.
  Supply the same covariates, weight column and release times as during
  training. Categories must belong to the fitted vocabulary.
- The leaderboard, ensemble weights and calibration rows describe the
  original series. Saved predictors retain those rows and the current
  history. Use `evaluate` on the next observed horizon to check accuracy
  for the new series.
- By default the new series receive point forecasts only. Opt in to pooled
  intervals or quantiles on each transfer only when the source errors are
  representative in scale and variability. Use the default pooling by
  horizon or `by=()` across leads. Per-ID calibration has no matching
  errors for new IDs. Check coverage locally.
- `update` refreshes lag state using the scaling fixed at transfer.
  `refit_full()` and `update(..., refit=True)` retrain the selected models
  on the new panel only. To reselect the ensemble and calibrate intervals
  on that panel, run `fit` with reserved calibration windows.

To adjust intervals to the new series, call
[`source.transfer_intervals(history)`](transfer-intervals.md) on the
original predictor. Choose target replay, scale adjustment or importance
weighting and inspect the effective sample size per forecast.
