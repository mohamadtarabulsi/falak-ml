# SPDX-License-Identifier: SUL-1.0
"""Checks Spark XGBoost rows, shared trees and portable inference."""

import datetime
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import spark_stream
from tests import test_forecast_ridge_buffers as cases

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module", name="session")
def _session(tmp_path_factory):
    """Uses a real JVM, shuffle and Python workers in an isolated directory."""
    sql = pytest.importorskip("pyspark.sql")
    pytest.importorskip("xgboost", minversion="3.2")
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
    """Creates shuffled, uneven histories and deliberately delayed releases."""
    return pd.DataFrame(
        [
            {
                "unique_id": 2**53 + i,
                "ds": datetime.date(2026, 1, day),
                "y": i * day + day % 5 + (i + day) % 3,
                "available_at": datetime.date(2026, 1, day + int(day == 13)),
                "price.1": (i + day) % 5,
                "known_at": datetime.date(2026, 1, 17 if day == 17 else 1),
                "size": i,
                "volume": (i * day) % 7,
                "weight": 0.0 if i == 4 else 1 + day / 10,
            }
            for day in reversed(range(1, 25))
            for i in range(1, 7)
            if day >= (17 if i == 6 else i)
        ]
    )


def _sort(values):
    """Ignores Spark partition order while preserving full row alignment."""
    return values[np.lexsort(values.T)]


@pytest.mark.parametrize("strategy", ["stacked", "recursive", "direct"])
def test_matches_design_and_booster(session, strategy, tmp_path, monkeypatch):
    """Compares local eligible rows, actual Spark trees and saved forecasts."""
    pytest.importorskip("pyspark")
    spark = pytest.importorskip("xgboost.spark")
    original = spark.SparkXGBRegressor.fit
    fitted = []

    def capture(self, dataset):
        rows = dataset.select("features", "label", "weight").collect()
        model = original(self, dataset)
        values = np.asarray(
            [row.features + [row.label, row.weight] for row in rows],
            dtype=np.float32,
        )
        fitted.append((values, model.get_booster()))
        return model

    monkeypatch.setattr(spark.SparkXGBRegressor, "fit", capture)
    frame = _data()
    args = dict(
        known=("price.1",),
        past=() if strategy == "recursive" else ("volume",),
        static=("size",),
        horizon=2,
        sample_weight="weight",
    )
    options = dict(strategy=strategy, scale=strategy != "direct")
    features = None
    if strategy == "stacked":
        features = dict(rolling=(3,), seasonal=((3, 2),), expanding=True)
    build = forecast.lag_regression if features else forecast.regression
    recipe = dict(differences=(1,), log1p=True) if strategy == "stacked" else {}
    spec = build(**options, **(features or {}))
    if recipe:
        spec = forecast.transform(spec, **recipe)
    local = forecast.preprocess_regression(frame, spec, **args)
    learner = spark.SparkXGBRegressor(
        num_workers=2, n_estimators=3, max_depth=2, random_state=3
    )
    pooled = forecast.fit_spark_xgboost(
        session.createDataFrame(frame).repartition(3),
        estimator=learner,
        lag_features=features,
        **recipe,
        as_of="2026-01-25",
        **options,
        **args,
    )
    assert pooled.feature_names == local.feature_names
    assert len(fitted) == (2 if strategy == "direct" else 1)
    expected = local.to_frame()
    names = [*local.feature_names, "target", "sample_weight"]
    # pylint: disable-next=protected-access
    base = pooled._inner if recipe else pooled
    for index, (matrix, booster) in enumerate(fitted):
        selected = expected
        if strategy == "direct":
            selected = expected[expected["horizon"] == index + 1]
        np.testing.assert_array_equal(
            _sort(matrix), _sort(selected[names].to_numpy(dtype=np.float32))
        )
        # Compare post-conversion numeric trees to the actual collective fit.
        trees = base._estimators[index]  # pylint: disable=protected-access
        np.testing.assert_allclose(
            trees.predict(matrix[:, :-2]),
            booster.inplace_predict(matrix[:, :-2]),
            atol=1e-5,
        )
    future = pooled.make_future_dataframe().assign(
        known_at="2026-01-24", **{"price.1": 3}
    )
    path = tmp_path / "model.falak"
    forecast.save_regression(pooled, path)
    loaded = forecast.load_regression(path)
    pd.testing.assert_frame_equal(
        loaded.predict(future=future), pooled.predict(future=future)
    )
    if strategy == "stacked":
        worker = spark_stream.start_spark_regression(
            session.createDataFrame(frame), fitted=loaded
        )
        try:
            outputs = worker.predict(
                horizon=2, future=session.createDataFrame(future)
            )
            cases.check(
                outputs.toPandas(),
                loaded.predict(future=future).assign(model="xgboost"),
            )
        finally:
            worker.unpersist(blocking=True)
    update = frame.loc[frame.ds == datetime.date(2026, 1, 24)].assign(
        ds="2026-01-25", available_at="2026-01-25"
    )
    updated = pooled.update(update)
    next_future = updated.make_future_dataframe().assign(
        known_at="2026-01-25", **{"price.1": 4}
    )
    pd.testing.assert_frame_equal(
        loaded.update(update).predict(future=next_future),
        updated.predict(future=next_future),
    )


@pytest.mark.parametrize("column", ["available_at", "known_at"])
def test_unreleased_inputs(session, column):
    """Never trains with a single input published on or after issue time."""
    pytest.importorskip("pyspark")
    spark = pytest.importorskip("xgboost.spark")
    frame = _data()
    frame.loc[0, column] = datetime.date(2026, 1, 25)
    with pytest.raises(ValueError, match=column):
        forecast.fit_spark_xgboost(
            session.createDataFrame(frame),
            estimator=spark.SparkXGBRegressor(),
            as_of="2026-01-25",
            known=("price.1",),
        )


def test_invalid_history(session):
    """Checks global weight mass, float32 range and worker granularity."""
    pytest.importorskip("pyspark")
    spark = pytest.importorskip("xgboost.spark")
    frame = _data()

    def fit(data, workers=2):
        forecast.fit_spark_xgboost(
            session.createDataFrame(data),
            estimator=spark.SparkXGBRegressor(num_workers=workers),
            as_of="2026-01-25",
            sample_weight="weight",
        )

    with pytest.raises(ValueError, match="positive sample_weight"):
        fit(frame.assign(weight=0.0))
    with pytest.raises(ValueError, match="float32"):
        fit(frame.assign(weight=1e48))
    with pytest.raises(ValueError, match="example per worker"):
        fit(frame, len(frame))
    with pytest.raises(ValueError, match="local Spark slots"):
        fit(frame, 3)


def test_invalid_setup():
    """Rejects unsupported Spark options before scheduling any data jobs."""
    pytest.importorskip("xgboost", minversion="3.2")
    pytest.importorskip("pyspark")
    spark = pytest.importorskip("xgboost.spark")

    def fit(estimator):
        forecast.fit_spark_xgboost(
            None, as_of="2026-01-25", estimator=estimator
        )

    with pytest.raises(TypeError, match="SparkXGBRegressor"):
        fit(object())
    with pytest.raises(ValueError, match="objective"):
        fit(spark.SparkXGBRegressor(objective="reg:absoluteerror"))
    with pytest.raises(ValueError, match="parameters"):
        fit(spark.SparkXGBRegressor(max_depth=9))
    with pytest.raises(ValueError, match="parameters"):
        fit(spark.SparkXGBRegressor(features_col="ignored"))
