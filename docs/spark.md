# Forecast many independent series with Apache Spark

Use `spark_predict` to train and forecast each series, `spark_backtest` to
score historical windows, or `spark_run` to do both in one Spark job. Each
worker fits a fresh model per series and origin. Series can start and end on
different dates. Each needs a regular calendar at the requested frequency.

Run `python -m pip install "falak-ml[spark]"` and a Java runtime supported by
your PySpark version. Use the same Python environment on the driver and all
workers, including any packages used by custom models.

```python
from pyspark.sql import SparkSession, functions as F
from falak_ml import forecast

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.session.timeZone", "UTC")
history = spark.read.parquet("daily-sales.parquet")  # unique_id, ds, y

models = {
    "weekly": forecast.seasonal(7),
    "ridge": forecast.regression(strategy="stacked"),
}
rows = forecast.spark_run(
    history, models, horizon=7, windows=6, level=0.9
).persist()
try:
    errors = rows.where("split = 'backtest'").groupBy("model").agg(
        F.avg(F.abs(F.col("actual") - F.col("prediction"))).alias("mae")
    )
    errors.orderBy("mae").show()
    rows.where("split = 'future' AND model = 'auto'").write.parquet(
        "next-week.parquet"
    )
finally:
    rows.unpersist()
```

The score above weights every forecast row equally. The `auto` rows choose
models separately for each ID and lead using outcomes released before that
origin. The `selected_model` column identifies each choice. For future rows,
`actual` and `available_at` are null. Prediction alone skips backtesting,
selection and interval calibration.

## Publication times

Provide a string or integer `unique_id`, a date or timestamp `ds`, and a
numeric `y`. Output IDs are strings. Falak reads a `TIMESTAMP` with the date
and hour that the session time zone displays. It returns `TIMESTAMP_NTZ` values
on the same clock with microsecond precision. Set the session time zone to UTC
for hourly data, since local clocks repeat or skip an hour. If a label is
delayed, include its `available_at`. Otherwise it becomes available immediately
before the next period. A label released exactly at the origin stays out of
training. The model predicts through that gap before the scored horizon.

To use `known=["promo"]`, include the numeric promotion flag and its
`known_at` for every row through the last forecast date. Leave `y` null on
future rows. The worker rejects any requested feature published at or after
the origin that needs it.

## Execution

The functions return lazy batch Spark DataFrames. Data validation and model
fitting on workers run when an action starts. Use serializable model
callables and avoid capturing a Spark session in them. Spark's
[grouped pandas operation](https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.GroupedData.applyInPandas.html)
shuffles by ID and loads each complete series into a worker. Size worker memory
for the largest ID, even with `max_history`. A regression here learns only from
its own ID. Use [shared ridge forecasts](spark-pooled.md) to pool data across
IDs during training and take the fitted model offline.
