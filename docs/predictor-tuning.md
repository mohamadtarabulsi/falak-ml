# Tune and deploy a Predictor

Use `tune_predictor` to choose one recipe with rolling validation and fit it
on the full training panel. A `Predictor` template defines the horizon, feature
roles, release rules and score. The search leaves its fitted state untouched.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from falak_ml import forecast


data = pd.DataFrame(
    {
        "unique_id": "shop",
        "ds": pd.date_range("2024-01-01", periods=100),
        "y": [day + day % 7 for day in range(100)],
    }
)
template = forecast.Predictor(2, metric="mae", direction=True)
search = forecast.auto_search(("ridge", "extra_trees"), differences=False)
result = forecast.tune_predictor(
    data,
    template,
    suggest=search,
    trials=4,
    seed=7,
    windows=3,
    validation_refit=2,
    calibration_windows=4,
)
print(result.validation)
print(result.predictor.predict_quantiles(quantiles=(0.25, 0.75)))

with TemporaryDirectory() as directory:
    path = Path(directory) / "trials.falak"
    result.save(path)
    restored = forecast.PredictorTuningResult.load(path)
    pd.testing.assert_frame_equal(restored.validation, result.validation)
    pd.testing.assert_frame_equal(
        restored.predictor.predict(), result.predictor.predict()
    )
```

The example ranks trials by direction miss rate and breaks ties with mean
absolute error. Set `direction=False` to optimize the value metric alone.
Exact ties favor the earlier trial. All trials see the same validation origins
and release schedule. `validation_refit=2` retrains the regression on the first
and third validation windows. The default retrains every window.
`validation_refit=False` trains once per trial: 20 LightGBM trials with three
windows on 40 weekly series took 14 instead of 39 seconds on 4 processors.
The ranking of the trials can change. On two of three panels the same trial
won, on the third a worse one. See
[validation refits](predictor-refits.md) for the supported model types.

Four two-day blocks at the end of the training panel are reserved for
calibration. Selection cannot use those eight days. The winning recipe then
forecasts each calibration block from its own origin before the final fit.
Four examples per series and lead are enough to illustrate the API but give
coarse quantile estimates. Keep a separate later holdout for evaluating the
selected model.

## Tune a quality preset

Choose a [Predictor preset](predictor.md#choose-a-training-preset) to compare
fixed baselines and tuned regressions in one search. For example, keep the
simpler local baselines and spend the remaining trials tuning pooled models.

```python
winner = forecast.tune_predictor(
    data,
    template,
    preset="best_quality",
    exclude=("auto_ets", "dynamic_theta"),
    trials=10,
    seed=7,
    calibration_windows=4,
)
print(winner.best_params)
print(winner.predictor.predict())
```

Allow at least one trial per eligible recipe after exclusions. The first
pass uses each recipe's defaults. Extra trials rotate through the pooled
regressions, sampling lags, rolling windows, exponential averages, calendar
features, scaling and estimator settings together. If only fixed recipes
remain, the search ends after the first pass. A time limit or patience
can stop either pass early.

With `best_quality`, the default schedule uses up to five validation dates
and refits pooled models at an interval equal to the rounded square root
of the number of dates. Set `windows` and `validation_refit` to override
these defaults. Calibration stays outside selection. Use `suggest` instead
of `preset` to supply a custom search or Optuna hooks.

## Let trials difference the target

`auto_search` changes lags, windows and the estimator here, but not the target.
To search a [target transform](transforms.md) as well, write the
callable yourself. It takes an Optuna trial, so install
`pip install "optuna>=4,<6"` first. This one lets every trial choose between
the values and their changes from day to day.

```python
import optuna

space = forecast.auto_search("ridge", differences=False)


def suggest(trial):
    recipe = space(trial)
    if trial.suggest_categorical("difference", [False, True]):
        return forecast.transform(recipe, differences=1)
    return recipe


differenced = forecast.tune_predictor(
    data, forecast.Predictor(2), suggest=suggest, trials=8, windows=3
)
print(differenced.validation[["model", "mae"]])
print(differenced.best_params["difference"])
winner = suggest(optuna.trial.FixedTrial(differenced.best_params))
```

The last line rebuilds the winning recipe. Differences help with a level that
drifts, but not always. With one fixed LightGBM recipe on three panels of 40
weekly series, they cut the error on later dates by 13% once, raised it by 13%
once and by 2% once. So let the validation windows decide, and keep a later
holdout. Inside a callable, `auto_search` does not check that its longest lag,
two seasons, fits the shortest series. Choose `season_length` accordingly.

## Search settings and replay

- Omit `suggest` and `preset` to sample Ridge recipes. A custom
  `auto_search` must set
  `differences=False` and use candidates compatible with the template's
  feature roles. A callable taking an Optuna trial can also return one
  compatible recipe. An invalid trial raises immediately.
- `trials` limits the total across all families. `patience` stops the search
  after that many trials in a row without improvement.
- `time_limit` in seconds covers the search, the calibration and the final fit.
  A trial that is still running when the time is over is dropped and listed in
  `result.failures`. The first trial runs even on a short budget. The clock is
  read between fits, so one long fit can still end late.
- `result.parameters` records the settings by trial. For the first example,
  `search.replay(result.best_params)` rebuilds the winning recipe. Retain
  the training input, release dates and validation settings to repeat the fit.
- `result.save(path)` records the deployed predictor, sampled parameters,
  successful trial scores, failures and stopping details. The loader checks
  the winner against the fitted model and its validation scores. The trial
  archive contains no executable callback or fitted runners-up. For inference
  alone, save the smaller `result.predictor.save(path)` archive instead.
- The winning recipe must support [Predictor persistence](predictor.md).
  Restore trusted archives only. A checksum detects accidental changes to
  the embedded predictor. Anyone who can rewrite the archive can also
  replace its checksum. If the winner uses an external checkpoint, pass
  the same trusted `checkpoints=` recipes at load time.

## Failed trials

By default `tune_predictor` stops at the first error. With
`on_error="skip"`, a model that raises an error or returns unusable output
during validation loses all its windows. Inspect `result.failures` to see the
model, stage, exception type and message. The same table is available from
`result.predictor.failed_models()` after saving and loading the predictor.

Failed trials use time and trial slots, but do not count toward patience.
Only completed trials contribute to selection. The search still raises on
invalid shared data, recipe construction errors, an empty set of successful
trials or a failure fitting the selected model for deployment.

## Monitor validation and choose the sampler

With Optuna installed, use the same sampler and completion callbacks as
[forecast tuning](tuning-loss.md). Pass a callable `suggest` or choose
`sampler="tpe"` to enable Optuna. The default random search uses NumPy.

```python
import optuna


def sampler(family, seed):
    return optuna.samplers.RandomSampler(seed=seed)


def record(name, family, trial):
    print(name, family, trial.state.name, trial.value)


monitored = forecast.tune_predictor(
    data,
    template,
    suggest=forecast.auto_search("ridge", differences=False, sampler="tpe"),
    trials=3,
    windows=2,
    calibration_windows=2,
    sampler_factory=sampler,
    on_trial=record,
)
```

Each family gets its own sampler. The callback receives the finished trial
before the next budget check. Its value is the primary validation objective
(direction miss rate here). A skipped trial has state `FAIL` and no value.
No callback runs for final calibration or deployment. Neither hook is stored
in the predictor archive.
