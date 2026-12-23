# Search across model families

## Give each family a turn

Run `python -m pip install "falak-ml[forecast]"` and run this example from
the repository root. It gives each of three families two trials. The winner
is evaluated at two later origins. Replay uses only the recorded settings
and the same search definition.

```python
from falak_ml import forecast

search = forecast.auto_search(
    ["ridge", "extra_trees", "hist_boosting"],
    season_length=7,
    sampler="random",
    seed=42,
)
study = forecast.tune(
    "examples/daily.csv",
    horizon=3,
    windows=4,
    holdout=2,
    suggest=search,
    trials=6,
    seed=12,
)
print(study.best_params)
print(study.holdout)
recipe = search.replay(study.best_params)
future = forecast.predict("examples/daily.csv", {"selected": recipe}, horizon=3)
print(future)
```

Set `sampler="tpe"` for a separate adaptive Optuna study per family. Install
`pip install "optuna>=4,<6"` first. The default random sampler uses NumPy
alone to draw from the same ranges, with logarithmic sampling for scale
parameters such as Ridge's penalty. Both use a total trial budget and visit
families in order, returning to the first after each round. Allow at least
one trial per family. A time limit or patience setting can stop the search
before that budget runs out.

Each trial searches calendar features, recent or seasonal lags, rolling
means, exponential smoothing, forecast strategy, differencing and the
estimator settings below. For example, pass `strategies=("direct",)` or
`differences=False` to fix those choices. The season length counts data
periods. For daily data with a weekly pattern, 7 allows lags and rolling
windows up to 14 days, plus up to 7 days for differencing. Give every
training window enough released history for these inputs, the longest
forecast lead including any publication delay, and at least seven remaining
training rows if using nearest neighbors. Invalid trials raise an error.

## Tune a predictor with a short history

With twelve daily observations, reserve four for choosing ensemble weights.
That leaves eight for training and comparing two-day forecasts.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

day = np.arange(12)
data = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=len(day)),
    "y": 30 + day / 10 + np.sin(day),
})
study = forecast.tune_portfolio(
    data,
    forecast.Predictor(2, metric="mae", direction=True),
    windows="auto",
    ensemble_windows=2,
    trials=2,
)
for family, params in study.best_params.items():
    print(family, params["lags"], params["window"])
print(study.validation.n.tolist())
```

```text
ridge last 0
extra_trees last 0
[4, 4]
```

Both families score four targets at the same two origins. The first origin
has only four training rows. Each model uses the last observation
(`lags="last"`) and skips the rolling mean (`window=0`).

For `tune_predictor` and `tune_portfolio`, the defaults and
`auto_search(..., differences=False)` check the available training examples
at every selection, blending and calibration origin. Only feasible strategies,
lag sets and rolling windows enter the search. A nearest-neighbor search needs
seven examples to support its largest candidate. Delayed labels and zero
sample weights reduce the number of usable examples. These checks use the
release schedule and input roles without inspecting target values.

If no standard lag set fits, the search can use the last observation alone.
You can replay that choice with the original search definition. Automatic
validation drops early origins if no strategy fits. Explicit windows and
cutoffs stay fixed. You control feasibility when using custom callbacks.

## Match features to the season and forecast horizon

For daily counts with a weekly pattern, try a search that checks whether
each set of features will fit the available training history.

```python
from falak_ml import forecast

search = forecast.seasonal_search("ridge", season_length=7, nonnegative=True)
study = forecast.tune(
    "examples/daily.csv",
    horizon=3,
    windows=4,
    holdout=2,
    suggest=search,
    trials=6,
    seed=12,
)
print(study.best_params)
recipe = search.replay(study.best_params)
print(forecast.predict("examples/daily.csv", {"weekly": recipe}, horizon=3))
```

For a seven-day season, trials can use yesterday's value, the same day last
week, or pairs of lags such as 7 and 28. Horizons of two seasons or longer
also allow lags at the horizon and at multiples of the season. Smoothing
options include an exponential mean and complete seasonal averages ending
at the seasonal lag or the forecast horizon. For example, a seven-day
average at lag 3 uses observations from 9 through 3 days ago. Calendar
choices depend on the season. Daily data with a weekly cycle can use
weekday, month and year. Hourly data with a daily cycle can also use hour.

The target can stay on its original scale or be standardized per series.
Longer histories also allow first differences, optionally followed by a
seasonal difference. Set `differences=False` to turn both off. Set
`nonnegative=True` for counts or other nonnegative targets to also try
`log1p` before standardization or differencing. Search setup never reads
holdout values to decide whether to enable this option.

`history_limit` records the space available for features and differences.
The search checks each validation fold, accounting for `max_history`,
publication delays and known input release times. It leaves at least two
eligible examples per series and training lead, or seven if `knn` is a
candidate. The longest enabled difference chain counts against that limit.
If even lag 1 will not fit, use more history or try
`strategies=("recursive",)` to train just the one-step model. Check that
later forecasts still have sufficient history if publication delays change.

The same set of choices applies across trials, including resumed
`sampler="tpe"` studies. Keep the search definition and the winning
parameters together for replay. The seasonal rules adapt
[MLForecast's seasonal search](../THIRD_PARTY_NOTICES.md) to Falak's
training windows and release checks.

## Keep the features fixed

Use `search_preset` with Optuna to supply your own lag specification.

```python
import optuna

from falak_ml import forecast

suggest = forecast.search_preset(
    ["ridge", "elastic_net", "random_forest"],
    lags=[1, 7],
    windows=[7],
    strategy="stacked",
    seed=42,
)
result = forecast.tune(
    "examples/daily.csv",
    horizon=7,
    windows=6,
    holdout=3,
    suggest=suggest,
    trials=8,
    seed=12,
)
print(result.best_params)
winner = suggest(optuna.trial.FixedTrial(result.best_params))
```

Each trial picks one family and samples its own settings. A small trial budget
can miss a family. To spend the full budget on one, pass a single name such as
`forecast.search_preset("ridge", calendar=False)`. The calendar flag is sampled
unless fixed. Other [regression settings](regression.md) stay fixed. Each
validation window fits a fresh model. Only the winner reaches the holdout.

| Name | Settings searched |
| --- | --- |
| `linear` | Intercept |
| `ridge` | Penalty from 0.0001 to 1,000 |
| `lasso` | Penalty from 0.001 to 1 |
| `elastic_net` | Penalty from 0.001 to 1 and L1 ratio |
| `random_forest` | Tree count, depth, leaf size and feature fraction |
| `extra_trees` | Tree count, depth, leaf size and feature fraction |
| `gradient_boosting` | Tree count, depth, leaf size and learning rate |
| `hist_boosting` | Iterations, depth, leaf size, learning rate and L2 penalty |
| `knn` | Neighbor count from 1 to 7, weighting and distance |
| `huber` | Outlier threshold and L2 penalty |
| `svr` | Penalty, tolerance and radial basis kernel width |
| `catboost` | Tree count, learning rate, depth and L2 leaf regularization |
| `lightgbm` | Trees, rate, depth, leaf count and minimum samples per leaf |
| `xgboost` | Trees, rate, depth, child weight and row subsampling |

The four linear presets, nearest neighbors, Huber and support vector
regression standardize inputs on training rows. Tree ensembles search 32 to
160 trees or boosting rounds. The gradient and histogram boosting presets
limit depth to eight so tuned models fit the portable tree format. The
archives retain the gradient booster's minimum leaf size and the histogram
booster's L2 penalty when you reload and refit a model.

The three external boosters use the training
mean when all targets or all input rows are identical. Install each
requested booster by its package name before starting the search. The
`platform` extra includes Optuna and LightGBM.
`forecast.search_preset_names()` lists every supported family regardless of
local installations.

Keep the preset arguments, package versions and `result.best_params` together.
The preset seed controls estimator randomness. The [tuning](tuning.md) seed
controls trial sampling. Replaying with `FixedTrial` rebuilds a forecaster
ready for training on your [panel](regression.md).
