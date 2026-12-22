# SPDX-License-Identifier: SUL-1.0
"""Checks global Spark ridge forecasts against a single local fit."""

import datetime
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import spark_pooled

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
            if day >= (18 if i == 6 else i)
        ]
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_matches_local(session, strategy, tmp_path):
    """Checks the pooled solution, metadata, saved state and next-day update."""
    frame = _data()
    args = dict(
        known=("price.1",),
        past=() if strategy == "recursive" else ("volume",),
        static=("size",),
        horizon=3,
        sample_weight="weight",
    )
    options = dict(strategy=strategy, scale=strategy != "direct")
    local = forecast.fit_regression(
        frame,
        forecast.regression(
            linear_model.Ridge(alpha=0.7, solver="svd"), **options
        ),
        **args,
    )
    pooled = forecast.fit_spark_ridge(
        session.createDataFrame(frame).repartition(3),
        as_of="2026-01-25",
        alpha=0.7,
        **options,
        **args,
    )
    assert pooled.feature_names == local.feature_names
    assert pooled.training_rows == local.training_rows
    future = local.make_future_dataframe().assign(
        known_at="2026-01-24", **{"price.1": 3}
    )
    pd.testing.assert_frame_equal(
        pooled.predict(future=future),
        local.predict(future=future),
        check_exact=False,
        rtol=1e-9,
        atol=1e-9,
    )
    path = tmp_path / "model.falak"
    forecast.save_regression(pooled, path)
    loaded = forecast.load_regression(path)
    update = frame.loc[frame.ds == datetime.date(2026, 1, 24)].assign(
        ds="2026-01-25", available_at="2026-01-25"
    )
    updated = local.update(update)
    next_future = updated.make_future_dataframe().assign(
        known_at="2026-01-25", **{"price.1": 4}
    )
    pd.testing.assert_frame_equal(
        loaded.update(update).predict(future=next_future),
        updated.predict(future=next_future),
        check_exact=False,
        rtol=1e-9,
        atol=1e-9,
    )


def test_simple_history(session):
    """Matches plain unweighted Ridge with two near-collinear features."""
    frame = _data()[["unique_id", "ds", "y"]].copy()
    frame["y"] = 1e7 + frame["y"].astype(float)
    local = forecast.fit_regression(
        frame,
        forecast.regression(linear_model.Ridge(solver="svd"), scale=False),
    )
    pooled = forecast.fit_spark_ridge(
        session.createDataFrame(frame), as_of="2026-01-25", scale=False
    )
    np.testing.assert_allclose(
        pooled.predict()["prediction"],
        local.predict()["prediction"],
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("column", ["available_at", "known_at"])
def test_unreleased_inputs(session, column):
    """A single unreleased input must fail the entire job."""
    frame = _data()
    frame.loc[0, column] = datetime.date(2026, 1, 25)
    with pytest.raises(ValueError, match=column):
        forecast.fit_spark_ridge(
            session.createDataFrame(frame),
            as_of="2026-01-25",
            known=("price.1",),
        )


def test_invalid_histories(session):
    """Checks duplicate dates, zero mass, missing end dates and empty data."""
    frame = _data()
    history = session.createDataFrame(frame.assign(weight=0.0))
    with pytest.raises(ValueError, match="positive sample_weight"):
        forecast.fit_spark_ridge(
            history, as_of="2026-01-25", sample_weight="weight"
        )
    with pytest.raises(ValueError, match="as_of"):
        forecast.fit_spark_ridge(history, as_of="2026-01-26")
    with pytest.raises(ValueError, match="contiguous|[Dd]uplicate"):
        forecast.fit_spark_ridge(
            history.union(history.limit(1)), as_of="2026-01-25"
        )
    with pytest.raises(ValueError, match="at least one"):
        forecast.fit_spark_ridge(history.limit(0), as_of="2026-01-25")


def test_invalid_setup(session):
    """Rejects incompatible options before launching a job."""
    history = session.createDataFrame(_data())
    with pytest.raises(ValueError, match="alpha"):
        forecast.fit_spark_ridge(history, as_of="2026-01-25", alpha=0.0)
    with pytest.raises(ValueError, match="distinct"):
        forecast.fit_spark_ridge(
            history, as_of="2026-01-25", sample_weight="size", static=("size",)
        )


def _sort(frame):
    return frame.sort_values(["unique_id", "origin", "ds"], ignore_index=True)


def test_pooled_windows(session):
    """Checks simultaneous cutoffs across Spark batches against local CV."""
    frame = _data()
    frame = frame.loc[
        (frame["size"] < 6) & (frame.ds >= datetime.date(2026, 1, 5))
    ].copy()
    frame.loc[
        (frame["size"] == 1) & (frame.ds == datetime.date(2026, 1, 22)),
        "available_at",
    ] = datetime.date(2026, 1, 26)
    options = dict(
        horizon=2,
        step=1,
        known=("price.1",),
        sample_weight="weight",
        static=("size",),
        past=("volume",),
    )
    local = forecast.regression_backtest(
        frame,
        {
            "ridge": forecast.regression(
                linear_model.Ridge(solver="svd"), strategy="direct"
            )
        },
        windows=2,
        level=None,
        **options,
    ).predictions
    result = spark_pooled.predict_spark_ridge(
        session.createDataFrame(frame).repartition(3),
        n_windows=2,
        strategy="direct",
        **options,
    )
    actual = _sort(result.toPandas())
    assert set(actual.bridge) == {0, 1}
    pd.testing.assert_frame_equal(actual, _sort(local), check_dtype=False)
    frame.loc[frame.ds >= datetime.date(2026, 1, 22), "y"] = -5000
    changed = spark_pooled.predict_spark_ridge(
        session.createDataFrame(frame),
        n_windows=2,
        strategy="direct",
        **options,
    )
    pd.testing.assert_series_equal(
        actual.prediction, _sort(changed.toPandas()).prediction
    )


def test_pooled_live(session):
    """Predicts on workers with implicit releases and shuffled histories."""
    frame = _data()
    frame = frame.loc[
        (frame["size"] < 6) & (frame.ds >= datetime.date(2026, 1, 5))
    ]
    data = frame[["unique_id", "ds", "y"]]
    result = spark_pooled.predict_spark_ridge(
        session.createDataFrame(data), horizon=2
    )
    expected = forecast.predict(
        data,
        {"ridge": forecast.regression(linear_model.Ridge(solver="svd"))},
        horizon=2,
    )
    pd.testing.assert_frame_equal(
        _sort(result.toPandas()), _sort(expected), check_dtype=False
    )
    with pytest.raises(ValueError, match="known_at"):
        spark_pooled.predict_spark_ridge(
            session.createDataFrame(frame),
            horizon=2,
            n_windows=4,
            known=("price.1",),
        )


def test_staggered_windows(session):
    """Checks two origins with unequal starts against a manual pooled fit."""
    frame = _data()
    frame = frame.loc[frame["size"] < 6].copy()
    stop = datetime.date(2026, 1, 22)
    frame["available_at"] = frame.ds
    frame.loc[(frame["size"] == 1) & (frame.ds == stop), "available_at"] = (
        datetime.date(2026, 1, 26)
    )
    expected = forecast.fit_regression(
        frame.loc[frame.ds < stop],
        forecast.regression(linear_model.Ridge(solver="svd")),
        sample_weight="weight",
        horizon=3,
    ).predict()
    result = spark_pooled.predict_spark_ridge(
        session.createDataFrame(frame).repartition(3),
        horizon=2,
        step=1,
        n_windows=2,
        sample_weight="weight",
    )
    actual = _sort(result.toPandas())
    assert set(actual.train_end.dt.day) == {21}
    assert set(actual.bridge) == {0, 1}
    assert actual.n_train.tolist() == [
        count for count in range(21, 16, -1) for _ in range(4)
    ]
    # Recursive forecasts from a single released prefix overlap exactly.
    predicted = actual.drop_duplicates(["unique_id", "ds"], ignore_index=True)
    assert len(predicted) == 15
    pd.testing.assert_frame_equal(
        predicted[["unique_id", "ds", "prediction"]],
        expected[["unique_id", "ds", "prediction"]],
        check_dtype=False,
    )
    assert actual.groupby(["unique_id", "ds"]).prediction.nunique().max() == 1


def test_live_bridge_covariates(session):
    """Requires timely covariates through unequal bridges and horizon."""
    frame = _data()
    frame = frame[frame["size"] < 6].copy()
    frame["y"] = frame.y.astype(float)
    origin = datetime.date(2026, 1, 24)
    tail = (frame["size"] == 1) & (frame.ds == datetime.date(2026, 1, 23))
    frame.loc[tail | (frame.ds == origin), "y"] = np.nan

    def run(data, **options):
        return spark_pooled.predict_spark_ridge(
            session.createDataFrame(data),
            per_series=True,
            known=("price.1",),
            strategy="stacked",
            **options,
        )

    result = _sort(run(frame, as_of=origin).toPandas())
    assert result.bridge.tolist() == [1, 0, 0, 0, 0]
    assert np.isfinite(result.prediction).all()
    with pytest.raises(ValueError, match="requires as_of"):
        run(frame)
    with pytest.raises(ValueError, match="n_windows"):
        run(frame, as_of=origin, n_windows=1)
    with pytest.raises(ValueError, match="align"):
        run(frame, as_of="2026-01-24 12:00")
    with pytest.raises(ValueError, match="before as_of"):
        run(frame, as_of="2026-01-23")
    with pytest.raises(ValueError, match="known"):
        run(frame[frame.ds < origin], as_of=origin)
    frame.loc[tail, "known_at"] = origin
    with pytest.raises(ValueError, match="known"):
        run(frame, as_of=origin)


def test_frozen_windows(session):
    """Transfers fixed coefficients to new IDs without late observations."""
    day = pd.date_range("2026-01-01", periods=23)
    rows = pd.DataFrame(
        {
            "unique_id": "new",
            "ds": day.date,
            "y": day.day**2 % 17 + day.day / 2,
            "available_at": day.date,
        }
    )
    rows.loc[19, "available_at"] = day[21].date()
    frozen = forecast.fit_regression(
        rows.iloc[:16].assign(unique_id="old"),
        forecast.regression(linear_model.Ridge(), strategy="direct"),
        horizon=4,
    )

    def predict(frame):
        result = spark_pooled.predict_spark_ridge(
            session.createDataFrame(frame),
            horizon=2,
            n_windows=2,
            step=1,
            fitted=frozen,
        )
        return _sort(result.toPandas())

    actual = predict(rows)
    assert list(actual.bridge) == [1, 1, 2, 2]
    expected = frozen.transfer(rows.iloc[:19]).predict()
    np.testing.assert_allclose(
        actual.prediction, expected.prediction.iloc[[1, 2, 2, 3]]
    )
    shifted = pd.concat(
        [rows, rows.iloc[:22].assign(unique_id="earlier")], ignore_index=True
    )
    result = spark_pooled.predict_spark_ridge(
        session.createDataFrame(shifted),
        horizon=2,
        n_windows=2,
        step=1,
        per_series=True,
        fitted=frozen,
    )
    combined = _sort(result.toPandas())
    days = pd.to_datetime(combined.origin).dt.day
    assert list(days) == [20, 20, 21, 21, 21, 21, 22, 22]
    np.testing.assert_allclose(
        combined.prediction.iloc[:4], expected.prediction.iloc[[0, 1, 1, 2]]
    )
    np.testing.assert_allclose(combined.prediction.iloc[4:], actual.prediction)

    rows.loc[19:, "y"] = -5000.0
    np.testing.assert_allclose(predict(rows).prediction, actual.prediction)


def test_short_series_and_the_first_date_come_from_the_data(session):
    """Integer IDs and shuffled rows work, and the warning names the IDs."""
    data = _data()
    day = pd.to_datetime(data["ds"]).dt.day
    young = (data["unique_id"] == 2**53 + 6) & (day < 21)
    data = data[~young]
    whole = data[data["unique_id"] < 2**53 + 6]
    fit = spark_pooled.fit_spark_ridge
    expected = fit(session.createDataFrame(whole), as_of="2026-01-25")
    plain = fit(session.createDataFrame(whole))
    pd.testing.assert_frame_equal(plain.predict(), expected.predict())
    with pytest.warns(UserWarning, match=f"Left out {2**53 + 6}. .* 7 rows"):
        model = fit(session.createDataFrame(data), short="skip")
    pd.testing.assert_frame_equal(model.predict(), expected.predict())
