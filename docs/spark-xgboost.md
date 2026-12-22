# Fit one XGBoost forecast across Spark workers

Use `fit_spark_xgboost` when related series can share decision trees. Spark
prepares the training rows and XGBoost trains collectively across workers.
The result is a portable [fitted regression](global.md) with a short history
per series. You can move it to a laptop to predict or ingest new observations.

## Train and save

Run `python -m pip install "falak-ml[spark]" 'xgboost-cpu>=3.2,<4'` on the
driver and each worker. Use Spark Classic with a supported Java runtime
and the same Python packages throughout. Run this example in a fresh
directory. On a cluster, use the existing Spark session and read from a
stable table.

```python
import datetime

from pyspark.sql import SparkSession
from xgboost.spark import SparkXGBRegressor

from falak_ml import forecast

spark = (
    SparkSession.builder.master("local[2]")
    .appName("store-demand")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)
try:
    rows = [
        (
            str(store),
            datetime.date(2026, 1, day),
            store * day + day % 5,
            datetime.date(2026, 1, day + int(day == 13)),
        )
        for store in range(1, 5)
        for day in range(store, 25)
    ]
    history = spark.createDataFrame(
        rows, ["unique_id", "ds", "y", "available_at"]
    )
    fitted = forecast.fit_spark_xgboost(
        history,
        as_of="2026-01-25",
        horizon=3,
        strategy="stacked",
        estimator=SparkXGBRegressor(
            num_workers=2, n_estimators=8, max_depth=3
        ),
    )
    forecast.save_regression(fitted, "stores.falak")
finally:
    spark.stop()
```

The four stores start on different days. January 13 sales arrive a day
late. Falak checks release dates at each historical origin when building
lag inputs. Every series must end one period before `as_of`, with all
history released strictly before that date. For covariates and weights,
follow the [Spark ridge input rules](spark-pooled.md).

## Forecast offline

Copy `stores.falak` to a machine running the same Falak version with the
`forecast` extra. Spark and XGBoost are optional for this step.

```python
from falak_ml import forecast

restored = forecast.load_regression("stores.falak")
predictions = restored.predict()
assert len(predictions) == 12
print(predictions)
```

The file holds numeric tree tables and the context used to predict.
`restored.update(new_rows)` moves the same object forward by the new days
and keeps the trees. Save the file again to keep that state. To train new
trees, repeat the Spark fit on updated histories.

## Score past windows

Keep the last weeks out of the fit and compare them with forecasts.
`predict_spark_regression` issues every window on the workers with one set
of trees. To train again before each window, fit in a loop. This script
does both for two windows of three days.

```python
import datetime

import pandas as pd
from pyspark.sql import SparkSession
from xgboost.spark import SparkXGBRegressor

from falak_ml import forecast

spark = (
    SparkSession.builder.master("local[2]")
    .appName("store-windows")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.shuffle.partitions", "2")
    .getOrCreate()
)
options = dict(
    horizon=3,
    strategy="stacked",
    estimator=SparkXGBRegressor(num_workers=2, n_estimators=8, max_depth=3),
)
try:
    rows = [
        (str(store), datetime.date(2026, 1, day), store * day + day % 5)
        for store in range(1, 5)
        for day in range(store, 25)
    ]
    history = spark.createDataFrame(rows, ["unique_id", "ds", "y"])
    windows = []
    for day in (19, 22):
        cut = datetime.date(2026, 1, day)
        fitted = forecast.fit_spark_xgboost(
            history.where(history.ds < cut), as_of=cut, **options
        )
        if not windows:
            fixed = forecast.predict_spark_regression(
                history, fitted=fitted, horizon=3, n_windows=2
            ).toPandas()
        windows.append(fitted.predict().assign(origin=pd.Timestamp(cut)))
finally:
    spark.stop()

error = (fixed["actual"] - fixed["prediction"]).abs()
print("trained once", error.groupby(fixed["origin"]).mean())
keys = ["unique_id", "origin", "ds"]
refits = pd.concat(windows).merge(fixed[keys + ["actual"]], on=keys)
assert len(refits) == len(fixed) == 24
error = (refits["actual"] - refits["prediction"]).abs()
print("trained twice", error.groupby(refits["origin"]).mean())
```

## Plan the training job

- `stacked` shares a booster across leads and adds the lead as an input.
  `direct` runs a separate collective fit for every lead. `recursive`
  trains one step and feeds predictions into later steps.
- Each worker needs space for complete series and their training matrices.
  Direct and stacked designs can grow in proportion to the horizon.
  Spark repartitions rows for each booster. Set `num_workers` within
  the available simultaneous task slots and the number of eligible rows.
  The driver holds the trees and a bounded context for each series.
- If Spark loses a worker during training, Falak starts all workers again,
  up to three times, and repeats the unfinished booster. Each restart logs
  a warning.
- Training uses CPU histogram trees and squared error. Choose up to 256
  trees per fit and depth 1 through 8. You can also set `learning_rate`,
  `min_child_weight`, `subsample`, `random_state` and `verbosity`.
  Keep features, targets and weights within the finite float32 range.
  Falak controls the column names and repartitioning.
