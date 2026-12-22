# Forecast with changing groups

A store may sell more during a promotion. Give a pooled estimator ordinary
store demand, regional demand and demand on earlier dates with the same
promotion status. The status used for matching is the one planned for the
**target date**. Every lag still starts at the forecast origin.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt

dates = pd.date_range("2025-01-01", periods=60)
stores = pd.MultiIndex.from_product(
    [["East1", "East2", "West1"], dates], names=["unique_id", "ds"]
).to_frame(index=False)
stores["region"] = stores.unique_id.str[:-1]
stores["known_at"] = stores.ds - pd.Timedelta(7, "D")
stores["promo"] = np.where(stores.ds.dt.day_of_week >= 5, "sale", "regular")
stores["y"] = 20 + stores.ds.dt.day % 5 + 7 * (stores.promo == "sale")

groups = [
    forecast.LagGroup({1: [lt.Lag(1)]}),
    forecast.LagGroup({1: [lt.Lag(1)]}, groupby=["region"], time_agg="mean"),
    forecast.LagGroup(
        {1: [lt.RollingMean(14, min_samples=1)]}, partition_by=["promo"]
    ),
]
options = dict(groups=groups, horizon=3)
folds = forecast.grouped_backtest(stores, windows=3, **options)
print(forecast.scores(folds, by=("horizon",)))

fitted = forecast.fit_grouped_regression(stores, **options)
plan = fitted.make_future_dataframe()
plan["promo"] = np.where(plan.ds.dt.day_of_week >= 5, "sale", "regular")
plan["known_at"] = plan.ds - pd.Timedelta(7, "D")
predictions = fitted.predict(future=plan)
assert len(predictions) == 9
print(fitted.feature_names, fitted.training_rows)
print(predictions)
```

## Define a group's history

- Omit `groupby` to stay within a series, set `groupby=()` to pool all
  series, or pass static columns such as `["region"]`. Membership in a
  static group must stay constant within each ID.
- Set `partition_by` to one or more changing columns, optionally together
  with `groupby`. Only historical rows matching the target labels contribute.
  The example uses matching days in the preceding 14 calendar days. It
  does not reach further back to find 14 matches.
- Set `time_agg` to reduce each date to a single value before computing
  lags. Choose `mean`, `sum`, `min`, `max` or `count`. Use this for
  pooled point lags and exponentially weighted means. Without it, a
  rolling mean gives each eligible observation equal weight.
- Add numeric target-date features via `known=["price"]`. Key columns by
  themselves only select the observations that go into lag calculations.
  Numeric keys can also appear in `known` to supply the value directly.

## When data arrive

Use regular series that end on the same date, with complete historical
labels. Series can start on different dates. A backtest window skips a
series that had not started by its cutoff. Include
`available_at` for delayed observations. The default release is one
nanosecond before the following period. Labels must be available strictly
before the fit cutoff to train and strictly before each decision to
contribute to lags. Set `known_at` to the latest publication timestamp
among **all** changing keys and known features. Supply future rows for
every ID and forecast date, with every input published strictly before
the first forecast date. Static keys carry forward automatically.

By default, training skips rows with unavailable features and prediction
raises if a feature is missing. For sparse matches or unseen plans,
`missing="indicator"` adds missingness flags and fills unavailable lag
values with zero. The publication cutoff for future inputs still applies.

The default fits a separate standardized ridge regression for each lead.
Use `estimator=` to provide a cloneable regressor or `strategy="recursive"`
to feed forecasts back into later steps. Real labels released after the
first decision remain hidden across the entire forecast. The recursive
path recomputes grouped features after each step. For long horizons or
large panels, measure that cost on representative data.

Call `fitted.update(new_data)` to append complete consecutive dates for
all IDs in place or `fitted.transfer(history)` to obtain a new instance
with replacement history, potentially for new IDs. Both preserve the
trained coefficients. A replacement panel must reach at least the
original fit cutoff. This estimator keeps the complete panel in memory.
A forecast only reads the dates its longest window reaches, so a long
history costs little time. An expanding or exponentially weighted
statistic reads every date.

## Reuse a fitted model

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / "stores.falak"
    fitted.save(path)
    loaded = forecast.FittedGroupedRegression.load(path)

pd.testing.assert_frame_equal(loaded.predict(future=plan), predictions)
```

The archive includes the entire historical panel, publication dates, group
plans, feature names, fitted estimators and the original training cutoff.
Treat the file as sensitive if your source data is private. Saving works
with built-in lag transforms, plain text or numeric labels, the default
ridge model and supported linear and forest estimators as numbers. The
reader checks the archive and reconstructs the feature layout without
importing user code. Other estimators are [stored as Python
objects](persistence.md#save-any-model) and load with `trusted=True`.
