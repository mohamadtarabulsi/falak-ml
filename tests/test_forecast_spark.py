# SPDX-License-Identifier: SUL-1.0
"""Integration tests with local Spark executors and the pandas runner."""

import datetime
import os
import shutil
import sys

import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import spark

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module", name="session")
def _session(tmp_path_factory):
    """Uses a real JVM, shuffle and Python workers in an isolated directory."""
    sql = pytest.importorskip("pyspark.sql")
    pytest.importorskip("pyarrow")
    if not (shutil.which("java") or os.environ.get("JAVA_HOME")):
        pytest.skip("Requires Java for Spark executors")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYSPARK_PYTHON", sys.executable)
        patch.setenv("SPARK_LOCAL_IP", "127.0.0.1")
        patch.chdir(tmp_path_factory.mktemp("spark"))
        engine = (
            sql.SparkSession.builder.master("local[2]")
            .appName("forecast-test")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.sql.adaptive.enabled", "false")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .getOrCreate()
        )
        engine.sparkContext.setLogLevel("ERROR")
        try:
            yield engine
        finally:
            engine.stop()


def _data():
    """Returns two series with different starts, dates and magnitudes."""
    return [
        (2**53 + i, datetime.date(2026, 1, j), i * j + j % 7)
        for j in reversed(range(1, 28))
        for i in (1, 2)
        if i <= j < 25 + i
    ]


def _sorted(frame):
    """Normalizes Spark row order and timestamp precision."""
    keys = ["unique_id", "origin", "model", "horizon"]
    result = frame.sort_values(keys, ignore_index=True)
    for column in ("ds", "origin", "train_end", "available_at"):
        if column in result:
            result[column] = result[column].dt.as_unit("us")
    if "selected_model" in result:
        result["selected_model"] = result["selected_model"].fillna("")
    return result


@pytest.mark.parametrize("mode", ["predict", "backtest", "run"])
def test_per_series_fit_matches_local_runner(session, mode):
    rows = _data()
    source = session.createDataFrame(rows, ["unique_id", "ds", "y"])
    models = {
        "last": forecast.seasonal(1),
        "ridge": forecast.regression(strategy="stacked"),
    }
    options = {"horizon": 2, "max_history": 16}
    if mode == "backtest":
        options.update(windows=3, level=None)
    if mode == "run":
        options.update(windows=4, direction=True, level=0.5, step=1)
    distributed = getattr(spark, "spark_" + mode)(source, models, **options)
    result = distributed.toPandas()
    local = pd.DataFrame(rows, columns=source.columns)
    assert set(result.unique_id) == set(local.unique_id.astype(str))
    for key, series in local.groupby("unique_id"):
        observed = result[result.unique_id == str(key)]
        native = getattr(forecast, mode)(series, models, **options)
        if mode == "run":
            assert set(observed.split) == {"backtest", "future"}
            past = observed[observed.split == "backtest"].drop(columns="split")
            future = observed[observed.split == "future"]
            assert future[["actual", "available_at"]].isna().all().all()
            future = future.drop(columns=["actual", "available_at", "split"])
            pd.testing.assert_frame_equal(
                _sorted(past), _sorted(native.backtest)
            )
            pd.testing.assert_frame_equal(
                _sorted(future), _sorted(native.future)
            )
        else:
            pd.testing.assert_frame_equal(_sorted(observed), _sorted(native))


def test_worker_bridges_unreleased_target_and_projects_covariates(session):
    driver = os.getpid()

    def probe(history, future, *, freq):
        assert os.getpid() != driver
        assert freq == "D"
        assert len(history) == 2
        assert len(future) == 3
        assert list(future) == ["unique_id", "ds", "price.promo"]
        assert set(history.unique_id) == set(future.unique_id) == {"a"}
        value = history.y.iloc[-1]
        return future[["unique_id", "ds"]].assign(
            prediction=value + future["price.promo"]
        )

    data = session.createDataFrame(
        [
            (
                "a",
                f"2026-01-{i:02d}",
                y,
                f"2026-01-{i+1:02d}",
                i,
                "2025-12-10",
                999,
            )
            for i, y in enumerate([1, 2, 3, 999, None, None], 1)
        ],
        [
            "unique_id",
            "ds",
            "y",
            "available_at",
            "price.promo",
            "known_at",
            "unused",
        ],
    )
    data = data.withColumn("ds", data.ds.cast("timestamp"))
    result = (
        spark.spark_predict(
            data,
            {"probe": probe},
            known=["price.promo"],
            horizon=2,
            max_history=2,
        )
        .toPandas()
        .sort_values("ds")
    )
    assert result.prediction.tolist() == [8, 9]
    assert result.reference.tolist() == [3, 3]
    assert result.bridge.tolist() == [1, 1]


@pytest.mark.parametrize(
    ("known_at", "value", "message"),
    [
        ("2026-01-04", 1, "known_at must be strictly before origin"),
        ("2025-12-14", 2**53 + 1, "y loses precision"),
    ],
)
def test_worker_rejects_unsafe_data(session, known_at, value, message):
    errors = pytest.importorskip("pyspark.errors")
    data = session.createDataFrame(
        [
            ("a", f"2026-01-{i:02d}", value if i < 4 else None, 1, known_at)
            for i in range(1, 5)
        ],
        ["unique_id", "ds", "y", "promo", "known_at"],
    )
    plan = spark.spark_predict(
        data, {"last": forecast.seasonal(1)}, known=["promo"], horizon=1
    )
    with pytest.raises(errors.PythonException, match=message):
        plan.count()


def test_driver_checks_input_before_dispatch(session):
    source = session.createDataFrame(_data(), ["unique_id", "ds", "y"])
    with pytest.raises(ValueError, match="batch Spark"):
        spark.spark_predict(pd.DataFrame(), horizon=1)
    with pytest.raises(ValueError, match="distinct column names"):
        spark.spark_predict(source.select("*", "ds"), horizon=1)
    with pytest.raises(ValueError, match="string or integer"):
        spark.spark_predict(
            source.withColumn("unique_id", source.unique_id.cast("double")),
            horizon=1,
        )
    with pytest.raises(ValueError, match="known_at"):
        spark.spark_predict(source, horizon=1, known=["weather"])
    with pytest.raises(ValueError, match="sequence"):
        spark.spark_predict(source, horizon=1, known="weather")
    with pytest.raises(ValueError, match="distinct covariate names"):
        spark.spark_predict(source, horizon=1, known=["ds"])
    with pytest.raises(ValueError, match="booleans"):
        spark.spark_backtest(source, horizon=1, windows=2, select=1)


def test_timestamps_follow_the_session_clock(session):
    """Midnight in Chicago stays a daily grid across both clock changes."""
    other = session.newSession()
    other.conf.set("spark.sql.session.timeZone", "America/Chicago")
    days = pd.date_range("2025-10-20", "2026-03-20")
    rows = [
        (uid, day.date(), float(scale * day.day_of_week + i % 11))
        for scale, uid in enumerate("ab", start=1)
        for i, day in enumerate(days)
    ]
    dates = other.createDataFrame(rows, ["unique_id", "ds", "y"])
    stamps = dates.withColumn("ds", dates.ds.cast("timestamp"))
    hours = stamps.selectExpr("hour(to_utc_timestamp(ds, 'America/Chicago'))")
    assert {row[0] for row in hours.distinct().collect()} == {5, 6}
    models = {"last": forecast.seasonal(7), "ridge": forecast.regression()}
    issued, wanted = (
        _sorted(spark.spark_predict(data, models, horizon=3).toPandas())
        for data in (stamps, dates)
    )
    pd.testing.assert_frame_equal(issued, wanted)
    assert issued["ds"].min() == pd.Timestamp("2026-03-21")
    pooled, wanted = (
        forecast.fit_spark_ridge(data, as_of="2026-03-21", horizon=3).predict()
        for data in (stamps, dates)
    )
    pd.testing.assert_frame_equal(pooled, wanted)


def test_repeated_local_hour_is_rejected(session):
    """An hourly table in local time has two rows for one hour in November."""
    other = session.newSession()
    other.conf.set("spark.sql.session.timeZone", "America/Chicago")
    data = other.sql(
        "SELECT 'a' AS unique_id, "
        "timestamp_seconds(1762059600 + 3600 * id) AS ds, "
        "cast(id AS double) AS y FROM range(48)"
    )
    options = dict(as_of="2025-11-04", freq="h")
    with pytest.raises(ValueError, match="rows for a on 2025-11-02 01:00:00"):
        forecast.fit_spark_ridge(data, **options)
    other.conf.set("spark.sql.session.timeZone", "UTC")
    options["as_of"] = "2025-11-04 05:00"
    assert len(forecast.fit_spark_ridge(data, **options).predict()) == 1


def test_spark_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyspark.sql", None)
    with pytest.raises(ImportError, match=r"falak-ml\[spark\]"):
        spark.spark_predict(pd.DataFrame(), horizon=1)
