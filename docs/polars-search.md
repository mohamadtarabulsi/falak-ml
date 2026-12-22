# Select a model on a Polars table

Suppose stocking too little costs three times as much per unit as stocking
too much. Compare linear and ridge forecasts of daily orders using that cost.
Run `python -m pip install "falak-ml[columnar,platform]"` to run both examples.

```python
import polars as pl

from falak_ml import forecast

sales = pl.DataFrame({
    "unique_id": ["shop"] * 60,
    "ds": range(60),
    "y": [20 + day // 4 + 7 * (day % 7 == 6) for day in range(60)],
})


def stock_cost(fold, *, train_df):
    shortage = fold["y"] - fold["prediction"]
    return (shortage.abs() + 2 * shortage.clip(lower_bound=0)).mean()


validation = dict(freq=1, horizon=2, windows=3, holdout=1, loss=stock_cost)
baseline = forecast.auto_polars(
    sales.lazy(),
    families=["linear", "ridge"],
    strategies=["direct"],
    lags=(1, 7),
    **validation,
)
print(baseline.leaderboard.select("model", "loss", "mae"))
print(baseline.holdout)
```

The same `loss` works with a fixed model dictionary in `tune_polars`.
Each call receives one origin's scored rows with observed `y`, `prediction`,
`reference`, series ID, dates and lead. Use `train_df` to compute a scale or
benchmark from `unique_id`, `ds`, `y` and `available_at`. This history includes
only targets released strictly before that origin, even with delayed
publication. Both frames stay in Polars. Return a finite scalar. The lowest
average across scored origins wins. Put any weighting inside the loss and
leave the built-in ranking arguments at their defaults.

## Search a space of estimators and lags

Use Optuna for adaptive search. Here the sampler chooses both the amount of
regularization and whether to add yesterday's orders to the weekly lag.
Reserve the last window for a check on the selected model.

```python
import optuna
from sklearn.linear_model import Ridge


def recipe(trial):
    alpha = trial.suggest_float("alpha", 0.01, 10, log=True)
    recent = trial.suggest_categorical("recent", [False, True])
    lags = (1, 7) if recent else (7,)
    return Ridge(alpha=alpha), {"lags": lags, "strategy": "direct"}


def report(name, family, trial):
    print(name, family, trial.number, trial.state.name, trial.values)


settings = dict(
    validation,
    suggest=recipe,
    trials=4,
    seed=5,
    on_trial=report,
    storage=optuna.storages.InMemoryStorage(),
    study_name="shop-orders-v1",
)
first = forecast.tune_polars(sales, **settings)
continued = forecast.tune_polars(sales, resume=True, **settings)
print(continued.best_params)
print(continued.fitted.predict())
```

A recipe returns an unfitted estimator or an estimator paired with overrides
for its fit. Set the frequency and feature roles in shared options. Omit
`models`, `configurations` and shared `fit_kwargs`. For multiple families, pass
a mapping such as `suggest={"ridge": recipe, "tree": tree_recipe}`. Each
family gets a study and a turn in insertion order. An optional
`sampler_factory(family, seed)` builds each sampler. A single callable has
family `None`.

For persistence across processes, use a database URL such as
`storage="sqlite:///orders.db"`. Keep the study name, validation sample,
Polars version and comparison settings stable. Choose a new name when
changing callback behavior, external data or model versions. Keep one writer
per search. Resume rechecks the saved winner of each family on the current
folds. Replays count toward `trials` and do not trigger `on_trial`. New trials
call it after their state is recorded. The leaderboard and parameter mapping
describe the current run. The stored studies retain the earlier trials.
Resuming restarts the sampler and can repeat suggestions.

Only the winner is evaluated on the held-out window. Avoid changing the
recipe in response to those scores. The returned fit trains on all
available history for the next forecast.
