# SPDX-License-Identifier: SUL-1.0
"""Incremental Ridge forecasts on local Spark executors."""

import pandas as pd
import pytest

from falak_ml.forecast import spark_pooled
from falak_ml.forecast import spark_stream
from falak_ml.forecast import worker_regression
from tests import test_forecast_ridge_buffers as cases
from tests import test_forecast_worker_regression as trees
from tests import test_forecast_spark_pooled as pooled

pytestmark = pytest.mark.spark
_session = pooled._session  # pylint: disable=protected-access


def test_steps(session):
    """Repartitions two series, updates one and compares both snapshots."""
    histories = [
        cases.observations("a", "2025-01-01", 20),
        cases.observations("b", "2025-02-10", 20),
    ]
    trained = cases.fitted()
    data = session.createDataFrame(pd.concat([f.iloc[:16] for f in histories]))
    state = spark_stream.start_spark_ridge(data.repartition(2), fitted=trained)
    updates = session.createDataFrame(histories[0].iloc[16:18])
    new = state.update(updates.repartition(3))
    with pytest.raises(ValueError, match="omit y"):
        new.predict(horizon=2, future=data)
    with pytest.raises(ValueError, match="known inputs"):
        new.predict(horizon=2)

    for snapshot, stops in ((new, [18, 16]), (state, [16, 16])):
        grid = pd.concat(
            [cases.future(f, i) for f, i in zip(histories, stops, strict=True)]
        )
        result = snapshot.predict(
            horizon=2, future=session.createDataFrame(grid).repartition(2)
        )
        cases.check(
            result.toPandas(), cases.expected(trained, histories, stops)
        )
    keys = pd.concat(
        [cases.future(histories[0], 18), cases.future(histories[1], 16)]
    )[["unique_id", "ds"]].copy()
    cases.check(new.make_future_dataframe(2).toPandas(), keys)
    provided = session.createDataFrame(keys.head(1))
    missing = new.get_missing_future(provided.repartition(2), 2)
    cases.check(missing.toPandas(), keys.iloc[1:].copy())
    cases.check(
        new.make_future_dataframe(2, ids=["b"]).toPandas(),
        keys[keys["unique_id"] == "b"].copy(),
    )
    with pytest.raises(ValueError, match="horizon"):
        new.make_future_dataframe(0)
    selected = new.predict(
        horizon=2,
        ids=["a"],
        future=session.createDataFrame(cases.future(histories[0], 18)),
    )
    cases.check(
        selected.toPandas(), cases.expected(trained, histories[:1], [18])
    )
    with pytest.raises(ValueError, match="distinct"):
        new.predict(horizon=2, ids=["a", "a"], future=data)
    state.unpersist(blocking=True)
    new.unpersist(blocking=True)


def test_rolling(session):
    """Rejects a released-data violation without mutating the earlier state."""
    bridge = pytest.importorskip("py4j.protocol")
    errors = pytest.importorskip("pyspark.errors")
    trained = cases.fitted("recursive", known=False)
    frame = cases.observations("a", "2025-03-21", 21)
    state = spark_stream.start_spark_ridge(
        session.createDataFrame(frame.iloc[:16]), fitted=trained
    )
    bad = frame.iloc[16:17].assign(available_at=pd.Timestamp("2026-01-01"))
    with pytest.raises(
        (bridge.Py4JJavaError, errors.PythonException), match="available_at"
    ):
        state.update(session.createDataFrame(bad))
    for sort in ("string", "int"):
        unnamed = session.createDataFrame(frame.iloc[16:17]).selectExpr(
            f"cast(NULL AS {sort}) AS unique_id",
            *(f"`{name}`" for name in frame if name != "unique_id"),
        )
        with pytest.raises(
            (bridge.Py4JJavaError, errors.PythonException), match="non-null"
        ):
            state.update(unnamed)
    new = state.update(session.createDataFrame(frame.iloc[16:19]))
    state.unpersist(blocking=True)
    with pytest.raises(
        (bridge.Py4JJavaError, errors.PythonException),
        match="Unknown series ID",
    ):
        new.predict(horizon=2, ids=["x"]).collect()
    cases.check(
        new.predict(horizon=2).toPandas(),
        cases.expected(trained, [frame], [19], known=False),
    )
    new.unpersist(blocking=True)


def test_checkpoint(session, tmp_path):
    """Restarts from repartitioned Parquet records without the source cache."""
    trained = cases.fitted("recursive", known=False)
    frames = [cases.observations(uid, "2025-03-21", 21) for uid in "ab"]
    data = session.createDataFrame(pd.concat([f.iloc[:16] for f in frames]))
    first = spark_stream.start_spark_ridge(data, fitted=trained)
    updated = first.update(session.createDataFrame(frames[1].iloc[16:17]))
    path = str(tmp_path / "buffers")
    updated.checkpoint().write.parquet(path)
    first.unpersist(blocking=True)
    updated.unpersist(blocking=True)
    records = session.read.parquet(path)
    resumed = spark_stream.start_spark_ridge(
        records.repartition(3), fitted=trained, resume=True
    )
    latest = resumed.update(session.createDataFrame(frames[1].iloc[17:19]))
    cases.check(
        latest.predict(horizon=2).toPandas(),
        cases.expected(trained, frames, [16, 19], known=False),
    )
    resumed.unpersist(blocking=True)
    latest.unpersist(blocking=True)
    with pytest.raises(ValueError, match="Incomplete"):
        spark_stream.start_spark_ridge(
            records.limit(1), fitted=trained, resume=True
        )


def test_callbacks(session):
    """Runs recursive callbacks on repartitioned histories and cached state."""
    cases.check_callbacks(
        spark_stream.start_spark_ridge,
        spark_pooled.predict_spark_ridge,
        lambda frames: session.createDataFrame(
            pd.concat(frames, ignore_index=True)
        ).repartition(2),
        lambda result: result.toPandas(),
    )


def test_regression(session):
    """Scores and advances a portable forest on worker histories."""
    trees.check_remote(
        spark_stream.start_spark_regression,
        worker_regression.predict_spark_regression,
        lambda frames: session.createDataFrame(
            pd.concat(frames, ignore_index=True)
        ).repartition(2),
        lambda result: result.toPandas(),
    )
