# Choose a boosting round across forecast dates

Use `fit_boosted_cv` to choose one boosting budget for several rolling
validation windows. At each evaluation, Falak uses the trees through
that round to issue and score the entire forecast. The default score is
mean absolute error (MAE) in the original target units. In a recursive
weekly sales forecast, for example, Monday's prediction becomes an input
to Tuesday's forecast.

Install LightGBM for this example. For XGBoost, install `xgboost>=3,<4` and
pass `engine="xgboost"`. For CatBoost, see [rolling validation](catboost-cv.md)
or the [single-window workflow](boosting.md).

```sh
python -m pip install "falak-ml[forecast]" "lightgbm>=4.6,<5"
```

## Reserve a final week

The example holds back seven dates. The three validation weeks determine
the number of rounds. Only the last week measures the refit's performance.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import fit_boosted_cv

days = pd.date_range("2025-01-01", periods=105)
sales = pd.DataFrame(
    {
        "ds": days,
        "y": 40 + 12 * (days.day_of_week >= 5) + np.arange(len(days)) % 5,
        "available_at": days + pd.Timedelta(2, "D"),
    }
)
training, test = sales.iloc[:-7], sales.iloc[-7:]
run = fit_boosted_cv(
    training, windows=3, horizon=7, rounds=20, patience=4, learning_rate=0.2
)
print(run.history)
print(run.folds.query("iteration == @run.best_iteration"))
print(run.validation_predictions.groupby("origin")["prediction"].mean())

forecast = run.predict()
assert run.bridge == 2
assert forecast["ds"].tolist() == test["ds"].tolist()
comparison = forecast.merge(test, on="ds", validate="one_to_one")
print("Held-out MAE", (comparison["prediction"] - comparison["y"]).abs().mean())
```

## Read the results

- `history` gives every attempted round's mean across the windows. Each
  window has equal weight. `sample_weight="weight"` weights training
  examples and the errors within each window. Zero-weight targets remain
  available for building lags but contribute no training loss or score.
- `folds` reports each window's dates, training and validation counts, delay
  and validation scores at each round. `step` defaults to `horizon`. A smaller step scores
  some dates from more than one origin and produces overlapping errors.
- `best_iteration` is the earliest round with the best average score. All
  windows stop together after `patience` rounds without improvement or at
  `rounds`. `validation_predictions` holds the scored rows at the chosen
  round. Reusing these rows to estimate generalization can be optimistic.
- The final fit starts from scratch at the selected budget using all
  released history, optionally capped by `max_history` periods per series.
  Use `run.predict()` to receive only the requested leads.

## Choose what counts as an improvement

Suppose a move in the wrong direction costs as much as 20 percentage points
of symmetric mean absolute percentage error (sMAPE). Use a lead weight of
two for the first day, one for days two through five, and zero for the final
two days. All seven forecasts are still issued. Decide the scoring rule
before inspecting the held-out week.

```python
weighted = fit_boosted_cv(
    training,
    windows=3,
    horizon=7,
    rounds=20,
    patience=4,
    metric="smape",
    direction_penalty=20,
    horizon_weight=[2, 1, 1, 1, 1, 0, 0],
)
print(weighted.history[["iteration", "validation_loss"]])
print(weighted.by_horizon)
assert weighted.predict()["horizon"].max() == 7
```

- A direction miss means the prediction and actual value disagree on up,
  down or flat relative to the last target available at that issue. The
  reference stays fixed for the entire forecast, including delayed series.
- `validation_loss` above equals `validation_smape` plus 20 times
  `validation_miss_rate`. With `metric="mae"`, give the cost in target units.
  For strict direction priority, replace the penalty with `direction=True`.
  The smallest average miss rate wins, with value error breaking ties.
- For a mix of value, direction, bias, large errors and the worst lead, pass
  `metric="balanced"` or a custom `Ranking`. These already include direction.
  Scores are computed separately per window, so there is one error per series
  and lead in each bias calculation. Positive horizon weights scale the
  pooled terms. The worst lead compares means within the included leads.
- `horizon_weight` affects validation only. The weights multiply any
  `sample_weight` before averaging inside each window. At least one row per
  window needs a positive product. `by_horizon` reports the chosen round's
  scores per issue and contributing lead. `validation_mae` is always present.

## Match the release calendar

Supply a regular panel with shared dates for all IDs. Each fit uses the
common prefix of targets released strictly before its issue. The final
issue is the period after the last supplied target date. Validation ends
within the prefix released by then. In the example the last two labels
are unavailable at each issue. Falak forecasts those two dates internally
before predicting the requested seven days. If using `known` features, pass
`future=` to `run.predict()` with all nine dates and `known_at` earlier than
the issue. A value released exactly at issue time is too late.

Pass `model=regression(...)` or `model=lag_regression(...)` to customize
the features. The selected engine supplies the estimator. Direct models
share the stopping round across all leads. Use a direct or stacked model
for multi-step forecasts with `past` features. More windows and direct
leads require more memory because the learners advance together.

Set other training parameters by their name in the engine, for example
`params={"num_leaves": 63, "min_data_in_leaf": 20}`. The guide on one
validation window lists [what Falak sets](boosting.md#set-the-parameters-of-the-engine).

For schedules and observed labels that change over time, pass
`categorical_known` and `categorical_past` separately from static
`categorical` columns. Each fold checks levels against its own training rows.
See [Forecast with changing categories](boosting.md#forecast-with-changing-categories).

For per-series MAPE, RMSE or a callback that uses IDs and target dates,
see [choosing the boosting round by store and date](boosting-series.md).
