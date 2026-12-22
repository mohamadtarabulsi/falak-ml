# Tune a model and test it on later dates

Choose a search below, then run it once. This example uses
[weekly forecasts for two stores](../examples/daily.csv). From the
repository root, install `falak-ml[forecast]` and start with a small grid.

```python
from falak_ml import forecast

search = dict(
    models=forecast.grid(
        forecast.regression,
        lags=[(1, 7), (1, 7, 14)],
        strategy=["direct", "recursive"],
    )
)
```

To compare different [model families](forecast-catalog.md), replace
`search` with a mapping of names to forecasters.

```python
search = dict(
    models={
        "last week": forecast.seasonal(period=7),
        "forest": forecast.model("forest"),
        "ridge": forecast.model("ridge"),
    }
)
```

For a wider search, install `optuna` or `falak-ml[platform]`. Replace
`models` with a function that samples settings and returns a forecaster.
The seeded Optuna sampler starts with random trials, then uses earlier
validation scores to propose settings. Set seeds on stochastic models
separately.

```python
def suggest(trial):
    return forecast.model(
        "ridge",
        strategy=trial.suggest_categorical("strategy", ["direct", "recursive"]),
        lags=[1, 7, trial.suggest_int("lag", 8, 21)],
        estimator_kwargs={
            "alpha": trial.suggest_float("alpha", 0.01, 100, log=True)
        },
    )


search = dict(suggest=suggest, trials=10, seed=42)
```

## Evaluate and forecast

```python
sales = "examples/daily.csv"
result = forecast.tune(sales, horizon=7, windows=6, holdout=3, **search)
print(result.validation)
print(result.best_model, result.best_params)
print(result.holdout)
print(forecast.predict(sales, result.best, horizon=7))
```

Each candidate makes six weekly forecasts. Only outcomes released strictly
before `result.cutoff`, the first reserved origin, count toward selection.
This also applies when `step < horizon` or labels arrive late. The winner
has the lowest MAE across all eligible series and leads. Set
`direction=True` to minimize the share of wrong moves instead. MAE breaks
direction ties. Candidate order breaks any remaining ties.

Only the winner refits at the last three origins. Each fit can use earlier
outcomes once released. Inspect `result.predictions` for individual errors.
If you revise the search after seeing these errors, reserve fresh dates
for the next evaluation.

Every series must cover the same dates. Use
[`tune_predictor`](predictor-tuning.md) for series that start on different
dates.

`result.parameters` records grid arguments or sampled settings by trial
name. Explicit model mappings leave it empty. Keep the factory code and
any fixed settings alongside the sampled values to replay a trial.

## Limit search time

Pass `time_limit=120, patience=5` to `forecast.tune` or
`forecast.auto_forecast` to stop the search after two minutes or five
consecutive candidates without an improvement, whichever comes first.
Ties count toward patience. You can set either limit on its own.
Check `result.search` for the requested and completed candidate counts,
elapsed seconds and stopping reason.

The time limit is soft. Each candidate finishes all its validation windows
before the clock is checked, so even a short budget evaluates at least one
candidate. Grid and Optuna searches use the same rule. Data preparation,
testing on the later holdout and the final refit are outside the budget.

## Isolating candidate failures

The default `on_error="raise"` stops at the first error. For a mixed search,
set `on_error="skip"` and inspect `result.failures` for each failed model,
stage, exception type and message. If a model raises any error or returns
output that can't be used in even one validation window, the search discards
all its scores. Unusable output has missing or infinite values, the wrong
rows or the wrong shape. Only models that completed the same windows enter
the ranking and replay parameters.
For a custom forecasting callable the entire call is the model boundary.

A failed trial consumes a trial slot and elapsed time, but does not count
toward patience. The search raises if no candidate succeeds. Shared input
checks, errors constructing trial recipes and the winner's final holdout run
remain strict.
