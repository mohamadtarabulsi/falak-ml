# Tune model families and blend their winners

Use `tune_portfolio` to search for the best recipe within each family, then
measure how well the winners work together on later forecasts. For one winner
across the entire search, use [tune_predictor](predictor-tuning.md).

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

day = np.arange(120)
data = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=len(day)),
    "y": 30 + day / 10 + np.sin(day),
})
template = forecast.Predictor(2, metric="mae", direction=True)
result = forecast.tune_portfolio(
    data.iloc[:-2],
    template,
    windows=2,
    ensemble_windows=2,
    calibration_windows=3,
    trials=4,
    variants_per_family=2,
    seed=41,
)

assert len(result.winners) == 4
assert "miss_rate" in result.validation
print(result.validation)
print(result.best_params)
print(result.predictor.leaderboard())
future = result.predictor.predict()
error = future.prediction.to_numpy() - data.y.to_numpy()[-2:]
print("Held-out MAE", np.abs(error).mean())
print(result.predictor.predict_quantiles(quantiles=(0.25, 0.75)))
```

## Which observations influence the result?

1. Every trial uses the same early `windows` for selection. The predictor's
   metric, horizon weights and optional direction objective rank the trials.
   By default each family promotes its highest-ranked trial. Set
   `variants_per_family` to keep more, up to the number of successful
   trials for that family. The first round uses family names. Later rounds
   append `_2`, `_3` and so on, with extra underscores to avoid collisions.
   `result.winners` maps the deployed member names to trial IDs.
2. The family winners compete on the next `ensemble_windows`. The predictor
   uses those predictions to estimate greedy blend weights. A family can
   receive zero weight. The predictor's leaderboard reports this second stage.
3. Optional `calibration_windows` supply fresh forecast errors for prediction
   intervals and quantiles. Three windows only illustrate the interface.
   Use enough origins for the quantile resolution you need.
4. The returned predictor refits the winning recipes on the supplied history.
   Reserve additional dates outside this history for a final evaluation.
   Both earlier leaderboards influenced the fitted model.

Each block spans the forecast horizon. At each stage boundary the preceding
history ends before the first target still unavailable at that boundary,
across all series. Delayed releases can therefore require extra history.
`validation_refit` controls the refit cadence in the first two stages.
Calibration forecasts use a fresh fit at each origin.

## Start with a Predictor preset

A preset gives each eligible family its usual Predictor recipe first. Use
the remaining trials to tune pooled models while keeping simple baselines
in the comparison.

```python
quality = forecast.tune_portfolio(
    data.iloc[:-2],
    template,
    preset="medium_quality",
    windows=2,
    ensemble_windows=2,
    trials=12,
    variants_per_family=2,
    seed=41,
)
print(quality.family_order)
print(quality.parameters["trial-9"])
quality.save("quality.falak")
restored = forecast.PortfolioResult.load("quality.falak")
print(restored.predictor.predict())
```

With the daily history above, the first eight trials cover naive, seasonal,
ETS, Theta, Ridge, Extra Trees, histogram boosting and direct Ridge. The
next four tune one variant of each regressor. They jointly sample lag sets,
rolling means, exponential averages, calendar features, scaling and model
parameters. Each variant keeps its family's recursive, direct or stacked
strategy. Lookback is bounded by the released history at every search,
blend and calibration origin.

Use `preset="fast"` for a smaller comparison or
`exclude=("ets", "theta")` to omit the two local statistical fits above.
The same [Predictor presets](predictor.md) work here. Local and
neural recipes run once per search. If only those remain, search ends
after one pass. A preset replaces the `families` argument. Family counts
depend on frequency, history length, feature roles and sample weights.
The default validation schedule for `best_quality` and `best` refits every rounded
square root of the number of origins, calculated separately for the search
and the blend. Set `validation_refit=True` to retrain at every origin.

A pretrained preset keeps its published model unless the blend beats it with
90% confidence on at least three `ensemble_windows`, as in
[`Predictor.fit`](predictor.md#read-why-a-mix-was-chosen-or-set-your-own).
`print(result.predictor.choice)` gives the reason.

## Choose validation windows from released history

Set `windows="auto"` to reserve the blend and calibration dates first.
The planner uses up to five earlier non-overlapping horizons for selection.
It keeps two horizons of training history when possible and falls back to
one validation origin on short histories. With a preset, it also checks
which candidates can train after exclusions. A custom family callback
still needs to choose feasible lags. Omitting `windows` selects three
origins by default and uses automatic planning with `best_quality` or
`best`.

Here is a daily series with a weekly pattern and a rising level.

```python
import pandas as pd
from falak_ml import forecast

daily = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=36),
    "y": [100 + 2 * (day % 7) + day for day in range(36)],
})
run = forecast.tune_portfolio(
    daily,
    forecast.Predictor(2, metric="mae"),
    preset="fast",
    trials=3,
    windows="auto",
    ensemble_windows=2,
    calibration_windows=3,
)
scores = run.validation.set_index("family")
print(scores[["n", "mae"]].round(2).sort_index().to_string())
print(run.predictor.predict()["prediction"].round(2).tolist())
```

```text
           n   mae
family
naive     10  4.70
ridge     10  0.63
seasonal  10  7.00
[137.47, 140.36]
```

Each family scored ten targets from January 17 through 26. The blend
used January 27 through 30. Calibration used January 31 through February 5.
The two predictions cover February 6 and 7 after refitting on all 36 days.

## Choosing families and budgets

The default searches Ridge and Extra Trees with seeded NumPy draws. Pass
`families=forecast.auto_search(("ridge", "linear"), differences=False)`
to choose different families. You can also pass a mapping of family names to
Optuna callbacks that each accept a trial and return a managed predictor
recipe. Each callback has its own study. Choose recipes that support your
input roles, lags and available history.

The total `trials` budget must cover at least one turn per family. Allocation
is round-robin. A soft `time_limit` in seconds and global `patience` can end
the search between trials, even before all families run. The time limit
covers search, ensemble validation, optional calibration and final refits.
Search reserves a share of that time for the later fits, in proportion to
the planned number of validation windows and final refits at each stage.
Patience applies only to the initial trials.

After search, each promoted member completes all remaining fits together.
The first gets a turn even if the search ran over time. Later members start
only while time remains. A running fit is never interrupted. The blend uses
only the completed members. See `result.search` for the trial report and
`result.predictor.search_report` for deployment progress with cumulative
elapsed time when a deadline was set.

With `on_error="skip"`, trial estimator failures appear in `result.failures`.
Only families with a completed trial enter the next stage. If an estimator
then fails during validation, calibration or final fitting, all its rows
are discarded and `result.predictor.failed_models()` records the failure.
Invalid data and recipes still raise, as does a run with no usable member.

## Keep the portfolio and its search history

```python
result.save("portfolio.falak")
restored = forecast.PortfolioResult.load("portfolio.falak")
pd.testing.assert_frame_equal(restored.validation, result.validation)
pd.testing.assert_frame_equal(restored.predictor.predict(), future)
assert restored.best_params == result.best_params
```

This saves the winning predictor, per-family winners, scores, sampled
parameters, skipped trial diagnostics and any stopping report. Only the
winning recipes need to support [predictor persistence](predictor.md).
The search callbacks, losing models and optimizer state are omitted.
Loading restores the reports and forecasting model without resuming a
study. Use `checkpoints=` as for `Predictor.load` if a winner uses an
external checkpoint.

Keep the file private when the history, trial parameters or failure
messages contain sensitive information. The archive is limited to 1 GiB,
including up to 64 MiB of search metadata. The checksum detects an
accidental predictor mix-up. It does not authenticate the sender.

For deployment without the early trial records, continue to use
`result.predictor.save(path)` and `forecast.Predictor.load(path)`.
