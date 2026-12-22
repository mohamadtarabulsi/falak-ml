# Weight training targets in Polars

Use `sample_weight` to give more influence to observations that matter more
for a decision. For example, a store might care twice as much about demand
on weekends when it has less flexibility to adjust staffing.

Install the `columnar` extra. This example evaluates a model, saves it,
then updates its history when another day's sales arrive.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from falak_ml.forecast import PolarsFitted, polars_run

sales = pl.DataFrame(
    {
        "ds": range(85),
        "y": [100 + day // 7 + 30 * (day % 7 >= 5) for day in range(85)],
    }
)
history = sales.head(84).with_columns(
    priority=pl.when(pl.col("ds") % 7 >= 5).then(2.0).otherwise(1.0)
)
run = polars_run(
    history,
    freq=1,
    horizon=[1, 7],
    lags=[1, 7],
    sample_weight="priority",
    windows=4,
    step=7,
)
print(run.leaderboard)

with TemporaryDirectory() as directory:
    path = Path(directory) / "sales.falak"
    run.fitted.save(path)
    fitted = PolarsFitted.load(path)
    fitted.update(sales.tail(1))
    print(fitted.predict())
```

The same keyword works with [historical forecasts](polars-cv.md) in
`polars_cv` and with [a single fit](polars-run.md) in `fit_polars`. Supply a
column name distinct from the features, target and timestamps. Use a
Polars frame, lazy frame, CSV or Parquet file.

## How each fit uses weights

At a seven-day lead, a forecast issued on Monday for Sunday uses Sunday's
weight. Monday is the first period to predict. Each fit aligns weights by
series and target date after checking release times and the availability
of predictors. If a target is published at the cutoff, it must wait for a
later fit. Use weights known when the corresponding target is released.
Falak treats the weight as part of that release and cannot detect revisions
made later.

- Provide finite, nonnegative numbers on eligible training rows. Each
  trained lead needs positive total weight, including in stacked fits.
  Recursive models train only on lead one.
- The estimator must accept `sample_weight`. Pipelines pass weights to
  compatible steps such as `StandardScaler` and to the final regressor.
  Falak computes its own target transforms and lag features from history
  as usual. A zero-weight sale can still be a lag for another forecast.
- These weights affect fitting only. Calibration uses each eligible row
  equally. The leaderboard does too unless you set separate
  [horizon weights](polars-ranking.md).
- Prediction, update and reload use the fitted model without the weight
  column. An update advances history without fitting the estimator again.
  To change the learned weights, call `fit_polars` on the revised panel.
