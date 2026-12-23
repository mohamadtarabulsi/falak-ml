# Choose a probabilistic forecast

Use `auto_quantiles` to compare the forecasts you would have issued at
earlier dates. It accepts [native quantile regressions](tabular-quantiles.md),
[forests](forest-distribution.md) and other [probabilistic](probability.md)
models that return quantiles or samples. Omit `models` to compare gradient-boosted
trees in three ways: a separate model per lead, one that pools all leads and one
[masked](tabular-quantiles.md#choose-a-strategy) model.

| Preset | Candidates |
| --- | --- |
| `"boosted"` (default) | Direct, stacked and masked gradient-boosted quantile regressions |
| `"forest"` | Direct forest quantiles and 64 recursive sample paths |
| `"all"` | Boosted and forest models plus recursive quantile regression |
| `"local"` | Naive, seasonal naive, average, seasonal average, NPTS and kernel NPTS |
| `"statistical"` | ARIMA, AutoARIMA, Theta, local Kalman trends and ETS |
| `"counts"` | Poisson, hurdle and negative binomial count regressions |
| `"pretrained_fast"`, `"pretrained"` | [Chronos-3](chronos.md) mini or small without training, plus a seasonal naive baseline |
| `"pretrained_ensemble"` | Pretrained plus Theta, ETS, the masked model and a gradient-boosted model per lead, or one for all leads if there are more than 48 |
| `"best"` | The same with [larger weights](predictor-quality.md#start-with-a-pretrained-model), or without Chronos if it isn't installed |

The boosted models use small trees and learn from a sample of long tables: at
most 20,000 rows for each lead, or 100,000 for a model that pools all leads. A
fit then takes a few seconds for each probability, also on 50,000 hourly rows.
Compared with scikit-learn's `GradientBoostingRegressor`, each tree fitted to
a part of the rows, the pooled model had a 2% lower quantile loss on ten public
data sets of 7,000 to 16,000 rows, in a ninth of the time. In 18 tests on
smaller tables, the loss of both strategies fell by 1% to 3%, in a sixth to a
half of the time. For other trees or more rows, pass your own
`forecast.quantile_regression` with `estimator_factory` or `training_budget`.

The masked model divides each series by its mean size and sees the last 16
values, those near the same time a day, a week or a year ago, and the inputs
known for the date that it forecasts. That helps most with promotions. It reads
dates of a week or more apart as part of a year only if the history covers one.
It doesn't know row weights or inputs by lead, so fits with those leave it out.

Presets adapt to short histories. A boosted model or forest looks back up to 7
periods, or less if the first past date leaves no room for that, and a model
that would have no row to learn from is left out. With 30 months, for example,
you can compare them on a forecast of the next 12.

Supply either a preset or your own mapping of candidate names to models.
The pretrained presets need `falak-ml[chronos]` and download their weights
on first use. `windows` defaults to `"auto"`, which scores up to
five past forecast dates.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

day = np.arange(90)
sales = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=len(day)),
        "y": 20 + day / 10 + 4 * (day % 7 == 0),
    }
)
result = forecast.auto_quantiles(
    sales,
    models={
        "shared": forecast.quantile_regression(strategy="stacked"),
        "paths": forecast.forest_samples(samples=64, seed=5),
    },
    quantiles=(0.1, 0.5, 0.9),
    horizon=(1, 3),
    windows=6,
    min_samples=3,
)
print(result.leaderboard)
print(result.future[["model", "ds", "quantile", "prediction"]])
```

The example compares tomorrow and three days ahead. An integer horizon
requests every lead up to that length. Origins advance by the maximum lead
unless you set `step`. Each quantile candidate must return every requested
level. For sample paths, Falak computes marginal empirical quantiles at
each target date. This score measures marginal accuracy and leaves
dependence between dates untested.

Use `time_limit` in seconds or `patience` in completed trials to stop
between candidates. Pass `on_candidate` to log scores as each trial
finishes. Check `result.search` for progress and `result.skipped_models`
for names left untried. The [search budget example](predictor-quantiles.md#set-a-search-budget-and-watch-the-scores)
uses the same options through `Predictor.fit_quantiles`.

## Read the evidence

- `validation` contains predictions and labels released strictly before
  the live issue date. Use `available_at` for delayed labels. The same
  cutoff rule applies at every historical origin.
- `leaderboard` counts scored origin, series and lead combinations once
  across quantiles. Overlapping windows can target the same date more
  than once. The default ranks pooled pinball loss. `average="macro"`
  ranks mean per-series weighted quantile loss (WQL), which requires
  nonzero absolute target volume in each series. Pass
  `horizon_weight=(1, 0, 2)` to double the influence of lead three.
  Ties follow model order, with the ensemble last.
- With at least two models, Falak scores a convex blend by default. At each
  origin, it learns nonnegative weights summing to one from previously
  released outcomes with the same loss and lead weights used for ranking.
  A zero-weight lead contributes no training targets. For macro fits,
  each series is scaled by its weighted absolute target volume across
  all scored leads released before that origin. A series with zero volume
  enters training once its denominator is positive.
  Weights are shared across quantiles to preserve order. The default
  fits by lead. Use `by=("unique_id", "horizon")` for individual fits,
  `by=()` to pool, or `ensemble=False` to skip blending. Each group
  uses equal weights until it has `min_samples` released targets. Inspect
  `fits` for counts, cold starts and weights.
- Use `ensemble="boosted"` to train [one tree ensemble per quantile](stack.md#correct-bias-at-each-quantile)
  in place of the convex blend. This can correct a common bias even when
  every candidate predicts too low. The same release dates, groups,
  minimum sample counts and loss weights apply. These fits report counts
  and cold starts. Compare the new recipe on held-out dates.
- Use `ensemble="pooled", by=()` to [learn across quantiles](stack.md#learn-the-median-from-uncertainty).
  This lets the median depend on how wide the candidates' intervals are.
  Fit across series and leads when each has few validation dates.

`future` contains forecasts from the winner. Call
`result.predict_quantiles(updated_sales)` with complete updated history
to refit the selected recipe. If the blend won, it refits its components
and reuses the fitted combiner. Call `refresh` to train it again.
For known covariates include future rows with missing `y`, populated
covariates and `known_at` through the last lead. Past, static and
categorical roles follow the same rules as `probabilistic`.

Reserve later dates for an independent assessment. Selection reuses the
validation results.

## Save, predict and refresh

```python
result.save("sales.falak")
restored = forecast.AutoQuantiles.load("sales.falak")
pd.testing.assert_frame_equal(result.future, restored.future)

# Keep the same selection and refit its winning recipe.
next_forecast = restored.predict_quantiles(sales)

# Repeat selection with the same candidates, origins policy and scoring.
updated = restored.refresh(sales)
print(updated.leaderboard)
```

Replace `sales` with the complete updated panel when new observations arrive.
Both methods require a forecast origin at or after the saved cutoff.
`refresh` returns a new result and can change the winner and blend weights.

The archive contains the recipes, selection settings, validation evidence
and live forecasts. Loading replays scoring and blending without fitting
trees. It does not store fitted trees or a copy of the training panel.
Protect archives as data because they include series IDs, timestamps,
references and released outcomes. Use the same package versions for replay.

All presets support saving. Custom mappings may use
`baseline_quantiles`, `npts_quantiles`, `kernel_npts_quantiles`,
`npts_samples` and `kernel_npts_samples` with built-in kernels and calendars.
The statistical preset and custom mappings can save `arima_quantiles`,
`auto_arima_quantiles`, `theta_quantiles` and their `*_samples` counterparts.
Other supported path models include `ets_samples`, `auto_ets_samples`,
`auto_ces_samples`, `holt_winters_samples` with data-only settings and
`kalman_samples` with local trends or an explicit `KalmanSystem`.

You can also save `intermittent_quantiles`, `intermittent_samples` and
`prophet_samples` with holiday and seasonality settings. Refitting Prophet
requires the optional Prophet installation. Wrap SARIMAX, state-space ARIMA
or VARMAX in `state_space_quantiles` or `state_space_samples` to compare
those distributions. For joint dynamics, you can also use `vecm_quantiles`,
`vecm_samples`, `varima_samples` and `n4sid_samples`. Joint models, including
VARMAX and custom Kalman systems, need aligned series histories.

Count models support `poisson_quantiles`, `hurdle_quantiles`,
`negative_binomial_quantiles` and the corresponding `*_samples`
recipes with built-in estimators.

Regressions and forests can also be saved. Use
`quantile_regression` with scikit-learn gradient boosting and quantile loss,
or `forest_quantiles` and `forest_samples` with random forests or extra
trees. Saving requires scalar parameters, integer estimator seeds and
`n_jobs=1` or `None` for forests. Other callables remain usable in memory.
The versioned JSON payload is limited to 64 MiB. The checksum detects
accidental corruption. Load only files from trusted sources.
For a saved regression with residual calibration, use
[`select_quantiles`](quantile-selection.md).

## Score forecasts after the outcomes arrive

Keep the original result or reload its archive. Supply exactly one realized
`y` per forecast date and series, including zero-weight leads. In this example
day two is outside the requested horizon. The outcomes are illustrative.

```python
observed = pd.DataFrame(
    {"ds": result.future["ds"].drop_duplicates().sort_values(), "y": [31, 28]}
)
print(result.evaluate(observed, by=("horizon",), as_of="2025-04-04"))
print(result.predictions(observed)[["model", "ds", "quantile", "prediction", "actual"]])
```

`predictions` joins all frozen candidate and ensemble quantiles to outcomes.
`evaluate` uses the original averaging and horizon weights, excludes zero-weight
leads and counts series-date pairs in `n`. Pass `by=("unique_id",)`, group by
both columns or omit `by` for one score per model. Neither call retrains models
or changes the selected winner. Use fresh outcomes to assess any new choice
made after reading this table.

Pass `available_at` for delayed outcomes. Release defaults to one nanosecond
before the next period. With `as_of`, every outcome must have been released
strictly earlier. Omitting the cutoff assumes a complete offline evaluation.

Archives from the first format keep their original equal-row blend when you
load or save them. Calling `refresh` trains a new competition using the stored
horizon weights and averaging rule for both fitting and ranking.
