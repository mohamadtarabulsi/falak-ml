# SPDX-License-Identifier: SUL-1.0
"""Integration tests for independent forecasts on a local Ray cluster."""

import datetime
import os
import sys
import threading

import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import ray_exec

pytestmark = pytest.mark.ray


@pytest.fixture(scope="module", name="cluster")
def _cluster():
    """Starts a local instance without interfering with an existing cluster."""
    ray = pytest.importorskip("ray")
    if ray.is_initialized():
        pytest.skip("Requires an isolated local Ray runtime")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RAY_USAGE_STATS_ENABLED", "0")
        ray.init(
            address="local",
            num_cpus=2,
            include_dashboard=False,
            object_store_memory=128 * 1024**2,
        )
        try:
            yield ray
        finally:
            ray.shutdown()


def _data():
    """Returns shuffled IDs on daily and weekly calendars with release lags."""
    rows = []
    for key, freq in [("NA", "W-SUN"), ("001", "D")]:
        dates = pd.date_range("2025-01-01", periods=31, freq=freq)
        for i, stamp in enumerate(dates, 1):
            rows.append(
                (key, stamp, i + i % 4, stamp + datetime.timedelta(days=1))
            )
    return pd.DataFrame(
        rows, columns=["unique_id", "ds", "y", "available_at"]
    ).sample(frac=1, random_state=7)


@pytest.mark.parametrize("mode", ["predict", "backtest", "run"])
def test_parallel_matches_local(cluster, mode):
    data = _data()
    models = {
        "last": forecast.seasonal(1),
        "ridge": forecast.regression(strategy="stacked"),
    }
    calendars = {"NA": "W-SUN"}
    options = {"horizon": 2, "max_history": 16}
    if mode != "predict":
        options.update(windows=4, level=0.5, direction=True, step=1)
    actual = getattr(ray_exec, "ray_" + mode)(
        data, models, frequencies=calendars, **options
    )
    assert cluster.is_initialized()
    if mode == "run":
        expected = forecast.run_independent(
            data, models, frequencies=calendars, **options
        )
        pd.testing.assert_frame_equal(actual.backtest, expected.backtest)
        pd.testing.assert_frame_equal(actual.future, expected.future)
        pd.testing.assert_frame_equal(actual.leaderboard, expected.leaderboard)
    else:
        frames = [
            getattr(forecast, mode)(
                series, models, freq=calendars.get(key, "D"), **options
            )
            for key, series in data.groupby("unique_id")
        ]
        pd.testing.assert_frame_equal(
            actual, pd.concat(frames, ignore_index=True)
        )


def test_limits_outstanding_tasks(cluster, monkeypatch):
    counts = []
    wait = cluster.wait

    def track(refs, **kwargs):
        counts.append(len(refs))
        return wait(refs, **kwargs)

    monkeypatch.setattr(cluster, "wait", track)
    result = ray_exec.ray_predict(
        _data(), horizon=1, max_pending=1, frequencies={"NA": "W-SUN"}
    )
    assert counts == [1, 1]
    assert result.unique_id.unique().tolist() == ["001", "NA"]


def test_bridges_unreleased_outcomes_inside_worker(cluster):
    driver = os.getpid()

    def probe(history, future, *, freq):
        assert os.getpid() != driver
        assert freq == "D"
        assert len(history) == 3
        assert len(future) == 3
        assert list(future) == ["unique_id", "ds", "price"]
        assert history.y.iat[-1] == 7
        return future[["unique_id", "ds"]].assign(
            prediction=history.y.iat[-1] + future.price
        )

    dates = pd.date_range("2025-01-01", periods=10)
    frame = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": dates,
            "y": [*range(1, 8), 999, 999, None],
            "available_at": [t + datetime.timedelta(days=2) for t in dates],
            "price": range(10),
            "known_at": "2024-01-01",
            "unused": threading.Lock(),
        }
    )
    result = ray_exec.ray_predict(
        frame, {"probe": probe}, known=["price"], horizon=1, max_history=3
    )
    assert result.prediction.tolist() == [16]
    assert result.bridge.tolist() == [2]
    assert result.reference.tolist() == [7]
    assert cluster.is_initialized()


def test_worker_error_cancels_pending_tasks_and_leaves_cluster_running(
    cluster, monkeypatch
):
    data = _data().assign(promo=1, known_at="2024-01-01")
    data.loc[data.groupby("unique_id").ds.idxmax(), "y"] = float("nan")
    data.loc[data.unique_id == "001", "known_at"] = "2025-01-31"
    wait = cluster.wait
    cancel = cluster.cancel
    cancelled = []

    def first_series(refs, **kwargs):
        return wait(refs[:1], **kwargs)

    def record(ref):
        cancelled.append(ref)
        return cancel(ref)

    monkeypatch.setattr(cluster, "wait", first_series)
    monkeypatch.setattr(cluster, "cancel", record)
    with pytest.raises(
        ValueError, match="known_at must be strictly before origin"
    ) as exc:
        ray_exec.ray_predict(
            data, known=["promo"], horizon=1, frequencies={"NA": "W-SUN"}
        )
    assert "Series '001' with freq='D'" in exc.value.__notes__
    assert len(cancelled) == 1
    assert cluster.is_initialized()


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"max_pending": True}, "max_pending"),
        ({"frequencies": {"oops": "D"}}, "Unknown series ID"),
        ({"models": {"auto": forecast.seasonal(1)}}, "reserved name"),
    ],
)
def test_rejects_invalid_plan_before_scheduling(cluster, options, reason):
    assert cluster.is_initialized()
    with pytest.raises(ValueError, match=reason):
        ray_exec.ray_predict(_data(), horizon=1, **options)


def test_requires_explicit_runtime(monkeypatch):
    ray = pytest.importorskip("ray")
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="ray.init"):
        ray_exec.ray_predict(_data(), horizon=1)


def test_missing_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", None)
    with pytest.raises(ImportError, match=r"falak-ml\[ray\]"):
        ray_exec.ray_predict(_data(), horizon=1)
