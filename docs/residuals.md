# Historical forecast residuals

Use `forecast.residuals` to trace errors back to the dates forecasts were
issued. A positive residual means the model predicted too little. The
residual is **actual minus prediction**, so its mean has the opposite
sign from the `bias` column in `forecast.scores`.

## Find where a forecast misses

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

data = pd.DataFrame(
    {
        "unique_id": "north",
        "ds": pd.date_range("2025-01-01", periods=60),
        "y": 100 + 2 * np.arange(60),
    }
)
run = forecast.run(
    data,
    {"last": forecast.seasonal(1)},
    windows=5,
    horizon=3,
    step=1,
    select=False,
    ensemble=False,
)
report = forecast.residuals(run, metric="absolute")
print(report.by_horizon)
print(report.rows.nlargest(3, "score"))
assert report.by_horizon["mae"].tolist() == [2.0, 4.0, 6.0]
```

The baseline repeats the last observation. The series grows by two
units per day, so the third forecast in each window misses by six.
Overlapping windows contribute one row for every forecast issued. The
same observation can appear at several leads.

Pass a `Run`, a `RegressionBacktest` or a historical prediction table
such as the output of `backtest_staggered`. The report uses held-out
forecasts, without refitting. The training diagnostics in
`RegressionBacktest.fitted` measure how well a model reproduced examples
in its own training data. Keep those separate from out-of-sample errors.

- `rows` has one result per model, series, forecast origin and horizon.
  It includes target date `ds`, release time `available_at`, `actual`,
  `prediction`, `residual` and an optional `score`.
- `by_series`, `by_origin` and `by_horizon` summarize each model within
  that group. Each includes the count `n`, mean residual, MAE, RMSE and
  the mean of any additional score. Staggered series contribute where
  they have forecasts. Check counts before comparing models.
- Sample paths use the median across draws. Quantile forecasts must
  include the 0.5 quantile. For evaluation of the full distribution,
  use `forecast.distribution_scores`.

## Review only released outcomes

```python
def shortage_cost(actual, prediction):
    return 5 * np.maximum(actual - prediction, 0)


review = forecast.residuals(
    run,
    as_of="2025-02-28",
    last_points_only=True,
    metric=shortage_cost,
)
assert review.rows.horizon.eq(3).all()
assert review.rows.available_at.lt(pd.Timestamp("2025-02-28")).all()
print(review.by_origin)
```

`last_points_only=True` selects the furthest recorded lead of each
model, series and origin **before** applying the release cutoff. When
that label is still pending, the forecast window contributes no row.
A cutoff includes only releases strictly before the supplied timestamp
in naive UTC. No eligible outcomes raises `ValueError`. Omit `as_of`
to use the full historical record.

Choose `"absolute"`, `"squared"` or a pointwise function returning a
finite numeric vector of the same length as its inputs. The function
receives copies of the eligible actuals and predictions in report order.
For time-ordered monitoring, compute each score independently of the
other rows. Recompute the report at each review time with its own cutoff.

## Inspect aligned series

```python
errors = report.to_components(model="last", horizon=2)
print(errors.to_frame())
costs = review.to_components(model="last", value="score")
print(costs.to_array().shape)
```

Choose one model and one fixed horizon across dates, or one origin
across its horizons. The resulting `Components` carries each outcome's
release time. If the selected series cover different dates, work with
`rows` directly. Conversion requires a complete grid and never inserts
zeros for missing dates.
