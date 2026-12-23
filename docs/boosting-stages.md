# Control when a boosting run is evaluated

Suppose an unfilled order costs three times as much as unused inventory.
Choose the number of trees using that cost, give recent weeks more weight,
and check validation every four trees. This works with
[fit_boosted_cv](boosting-cv.md) and
[fit_polars_boosted_cv](polars-boosting.md). Run
`python -m pip install "falak-ml[forecast]" 'lightgbm>=4.6,<5'`.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import fit_boosted_cv

day = np.arange(112)
sales = pd.DataFrame(
    {
        "unique_id": "east",
        "ds": pd.date_range("2025-01-01", periods=len(day)),
        "y": 40 + day % 7 + 5 * np.cos(day / 10),
    }
)


def stock_cost(actual, prediction, weight):
    shortage = actual - prediction
    return weight @ np.maximum(3 * shortage, -shortage)


def report(row):
    print(row["iteration"], round(row["validation_custom"], 3))


result = fit_boosted_cv(
    sales.iloc[:-7],
    horizon=7,
    windows=3,
    metric=stock_cost,
    fold_weight=(1, 1, 2),
    rounds=30,
    eval_every=4,
    min_delta=0.01,
    patience=3,
    on_round=report,
    keep_predictions=True,
)

chosen = result.stage_predictions.query("iteration == @result.best_iteration")
assert len(chosen) == 21
forecast = result.fitted.predict()
actual = sales.iloc[-7:].y.to_numpy()
print("Final week cost", stock_cost(actual, forecast.prediction, np.ones(7) / 7))
```

Each window trains on targets released strictly before its forecast date.
The custom metric receives copies of three NumPy arrays for one window at a
time. They contain eligible actual values, forecasts in the original units
and normalized weights. The latter combine `horizon_weight` with any
`sample_weight`. Rows with zero weight are omitted. Return one finite real
number to minimize. This controls selection only. The booster still fits its
usual training objective. Use the built-in metrics for `direction` and
`direction_penalty`.

`fold_weight` orders windows from oldest to newest. Here the last week
accounts for half the aggregate cost. The weights must be nonnegative and
at least one must be positive. Even a zero-weight window must have valid
examples and receives a diagnostic score. Overlapping windows can reuse
targets, so these scores are correlated. Reserve untouched dates for the
final assessment.

## Read the results

* `history` shows aggregate losses at each evaluation. This example can
  reach rounds 4, 8, 12, 16, 20, 24, 28 and 30. The last batch never exceeds
  the requested training budget.
* The first evaluated round becomes the initial choice. Its replacement
  must reduce loss by **more than** `min_delta`. For lexicographic selection
  the threshold applies to the first differing criterion. Three consecutive
  evaluations without a replacement stop this run. Returning `False` from
  `on_round` also stops training. The callback receives a copy of the newest
  history row. Return `True` or `None` to continue.
* `folds` includes the validation cost at each issue. The custom score is
  `validation_custom`. MAE remains available as a diagnostic, including in
  the pandas per-lead breakdown.
* `validation_predictions` holds eligible rows at the chosen round.
  `keep_predictions=True` also retains every evaluated round in
  `stage_predictions`. Memory use grows with the number of evaluations.
  The default leaves `stage_predictions` as `None`.

For native Polars, pass a DataFrame or LazyFrame to
`fit_polars_boosted_cv` with the same scoring options. Its tables are Polars
DataFrames. The callback still gets a dictionary and the loss receives
NumPy arrays.
