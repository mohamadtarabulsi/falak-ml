# Compare tabular regressors on a Polars panel

Use `auto_polars` to search across learner families, training strategies and
seeded hyperparameters. The search evaluates each candidate on the same
rolling origins. Reserve later origins with `holdout` to check the selected
model before its final refit. You can also [calibrate the winner](polars-tuning.md#calibrate-the-winner-without-retraining)
using the reserved forecasts. The learner receives NumPy arrays. Polars
handles input, feature construction, fold alignment and results.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from falak_ml import forecast

history = pl.DataFrame(
    {
        "unique_id": ["north"] * 60 + ["south"] * 60,
        "ds": list(range(60)) * 2,
        "y": [10 + i // 7 + i % 7 for i in range(120)],
    }
)
result = forecast.auto_polars(
    history.lazy(),
    freq=1,
    horizon=(1, 3),
    horizon_weight=(2, 0, 1),
    windows=3,
    holdout=2,
    lags=(1, 7),
    families=("ridge", "linear"),
    rounds=2,
    seed=17,
)
print(result.leaderboard)
print(result.best_model, result.holdout)
assert result.holdout_predictions["ds"].min() > result.backtest["ds"].max()

with TemporaryDirectory() as folder:
    path = Path(folder) / "demand.falak"
    result.fitted.save(path)
    future = forecast.load_polars(path).predict()

assert sorted(future["ds"].to_list()) == [60, 60, 62, 62]
print(future)
```

Here the next period carries twice the weight of the third period. The
second period is absent from the scores. Recursive learners still generate
its intermediate prediction. Each fold uses only labels released strictly
before the forecast origin. Results include the rolling predictions for
every completed candidate in `backtest` and separate predictions for the
winner in `holdout_predictions`.

## Choose the search

- The default `portable` preset includes ridge, ordinary least squares,
  lasso, elastic net, random forests and extra trees. All six support
  offline saving. Set `preset="expanded"` to add gradient boosting,
  histogram gradient boosting and any installed LightGBM, XGBoost and
  CatBoost packages. Archive support depends on the estimator. Use the
  portable preset if every possible winner must support saving.
- A single step defaults to direct training. Longer horizons compare
  stacked, direct and recursive strategies. Supplying `past` for multiple
  steps or selecting known columns by lead excludes recursive training.
  Use `strategies=("direct",)` to fit one model per lead.
- `rounds` starts with default hyperparameters, then tries additional
  settings for each family and strategy. Linear regression has only two
  configurations. Set individual options by candidate name, for example
  `configurations={"ridge_direct": {"lags": (1, 2, 7)}}`.
- Without a budget, candidates using shared feature settings reuse fold
  designs. With `time_limit` or `patience`, selection checks the budget
  after each candidate. A running fit and the final refit can finish later.
- `on_error="skip"` leaves out candidates that fail and lists them in
  [`result.failures`](polars-tuning.md#control-the-search).

See [Polars tuning](polars-tuning.md) for direction penalties, evaluation
schedules and custom estimators, and [Polars forecasting](polars-run.md)
for covariate roles, release times and updates.
