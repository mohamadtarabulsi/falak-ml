# Select forecasts by the cost of shortages

When ordering too little costs three times as much as ordering too much,
optimize that cost directly. Scale errors by each shop's recent average sales
so a busy shop does not dominate the search. This example uses the [two-shop
panel](../examples/daily.csv) and the last four weeks of history at each
forecast origin. Install `falak-ml[forecast]` and `optuna` from the repository
root to run the example.

```python
import optuna
from falak_ml import forecast


def order_cost(rows, *, train_df):
    scale = train_df.groupby("unique_id").y.mean().clip(lower=1)
    shortage = rows.actual - rows.prediction
    cost = 3 * shortage.clip(lower=0) + (-shortage).clip(lower=0)
    return (cost / rows.unique_id.map(scale)).mean()


def suggest(trial):
    return forecast.seasonal(period=trial.suggest_int("period", 1, 7))


def sampler(family, seed):
    return optuna.samplers.RandomSampler(seed=seed)


completed = []


def record(name, family, trial):
    completed.append((name, trial.params, trial.state.name, trial.value))


result = forecast.tune(
    "examples/daily.csv",
    horizon=7,
    windows=4,
    holdout=2,
    max_history=28,
    loss=order_cost,
    suggest=suggest,
    trials=8,
    seed=7,
    sampler_factory=sampler,
    on_trial=record,
)
assert len(completed) == 8
assert result.validation.loss.is_monotonic_increasing
assert result.holdout.model.item() == result.best_model
print(result.best_params)
print(result.holdout[["model", "mae", "loss"]])
```

## What the loss receives

Each call gets one candidate at one origin. `rows` contains predictions,
actuals, series IDs, horizons, target dates, origin and release times.
`train_df` contains the same history used to make those predictions. It
excludes targets unavailable at that origin and respects `max_history`.
Compute scales from that history so earlier windows never see later sales.
Falak supplies copies of both frames.

- During selection only targets released strictly before `result.cutoff`
  count. An origin with no eligible rows is skipped. Even a partial origin
  gets one vote in the mean loss. Return one finite real number per call.
- Lower is better. Candidate order resolves ties. The winning model is
  then refit at each held-out origin and scored on the full holdout. The
  holdout never feeds the sampler. Keep the loss deterministic and avoid
  accessing data or fitted state from outside these windows.
- The same loss works with a [grid or named models](tuning.md) without
  Optuna. It replaces built-in ranking options. Apply any series, lead or
  direction costs inside the loss. Standard error columns remain available.

## Control a search

`sampler_factory(family, seed)` should return a fresh Optuna sampler per
[automatic search](automatic.md) family. A custom `suggest` uses a single
study with `family=None`. With no factory Falak uses its seeded TPE sampler.

`on_trial(name, family, trial)` receives the global trial name, family and
Optuna frozen trial after the study records each score. With
`on_error="skip"` a skipped estimator failure has state `FAIL` and no value.
The hook runs before early stopping, so the final attempted trial is included.
It never receives holdout scores. Loss and hook exceptions stop the run.
Both hooks require an Optuna-backed search. The NumPy random search does
not create a study.
