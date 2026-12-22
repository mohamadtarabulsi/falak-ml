# SPDX-License-Identifier: SUL-1.0
"""Exercises independent fits across a real pair of Dask worker processes."""

import os
import sys
import threading

import pandas as pd
import pytest

from falak_ml import forecast


@pytest.fixture(name="client", scope="module")
def _client():
    """Starts two local workers reachable only from this machine."""
    distributed = pytest.importorskip("distributed")
    with distributed.LocalCluster(
        host="127.0.0.1",
        dashboard_address="127.0.0.1:0",
        scheduler_kwargs={"dashboard": False},
        processes=True,
        n_workers=2,
        threads_per_worker=1,
        memory_limit=0,
    ) as cluster:
        with distributed.Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(2, timeout=30)
            yield client


@pytest.fixture(name="mixed")
def _mixed():
    """Includes a delayed label and a known feature on distinct calendars."""
    parts = []
    for key, freq in (("week", "W-SUN"), ("day", "D")):
        dates = pd.date_range("2025-01-01", periods=32, freq=freq)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": dates,
                    "available_at": dates + pd.Timedelta(1, "D"),
                    "y": list(range(30)) + [None, None],
                    "price": range(32),
                    "known_at": "2024-01-01",
                }
            )
        )
    return pd.concat(parts).sample(frac=1, random_state=42)


def test_distributed_matches_local_fits(client, mixed):
    options = dict(
        frequencies={"week": "W-SUN"},
        known=["price"],
        horizon=2,
        windows=3,
        step=1,
        level=0.5,
        direction=True,
    )
    expected = forecast.run_independent(mixed, **options)
    # Unused inputs do not need to be serializable on the cluster.
    mixed["private"] = [threading.Lock()] * len(mixed)
    actual = forecast.run_independent(mixed, client=client, **options)
    for name in ("backtest", "future", "leaderboard"):
        pd.testing.assert_frame_equal(
            getattr(actual, name), getattr(expected, name)
        )
    assert actual.future.groupby("unique_id").bridge.first().to_dict() == {
        "day": 1,
        "week": 0,
    }


def test_distributes_local_models_across_processes(client, mixed):
    distributed = pytest.importorskip("distributed")

    def identify(history, future, *, freq):
        key = history.unique_id.iat[0]
        assert set(history.unique_id) == set(future.unique_id) == {key}
        assert "y" not in future
        assert freq == ("D" if key == "day" else "W-SUN")
        # Both one-thread workers must be running fits at the same time.
        distributed.Event(key).set()
        other = "week" if key == "day" else "day"
        assert distributed.Event(other).wait(timeout=15)
        return future[["unique_id", "ds"]].assign(prediction=os.getpid())

    result = forecast.run_independent(
        mixed,
        {"pid": identify},
        frequencies={"week": "W-SUN"},
        horizon=1,
        windows=2,
        client=client,
    )
    pids = set(client.run(os.getpid).values())
    assert len(pids) == 2
    assert os.getpid() not in pids
    assert set(result.backtest.prediction) == set(result.future.prediction)
    assert set(result.future.prediction) == pids


def test_worker_error_keeps_context_and_client_usable(client, mixed):
    mixed.loc[mixed.unique_id == "day", "known_at"] = "2025-01-30"
    unrelated = client.submit(sum, [1, 2])
    with pytest.raises(ValueError, match="known_at") as caught:
        forecast.run_independent(
            mixed,
            {"last": forecast.seasonal(1)},
            frequencies={"week": "W-SUN"},
            known=["price"],
            horizon=1,
            windows=1,
            client=client,
        )
    assert "Series 'day' with freq='D'" in caught.value.__notes__
    assert unrelated.result() == 3
    assert client.submit(sum, [3, 4]).result() == 7


def test_rejects_closed_client(client, mixed):
    distributed = pytest.importorskip("distributed")
    other = distributed.Client(client.scheduler.address, set_as_default=False)
    other.close()
    with pytest.raises(ValueError, match="running synchronous Dask Client"):
        forecast.run_independent(mixed, client=other, horizon=1, windows=1)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (dict(workers=2), "workers=1"),
        (dict(known="price"), "known"),
        (dict(known=[None]), "known"),
        (dict(known=None), "known"),
        ({}, "synchronous Dask Client"),
    ],
)
def test_rejects_invalid_client_options(mixed, options, message):
    pytest.importorskip("distributed")
    with pytest.raises(ValueError, match=message):
        forecast.run_independent(
            mixed, client=object(), horizon=1, windows=1, **options
        )


def test_missing_optional_dependency(monkeypatch, mixed):
    monkeypatch.setitem(sys.modules, "distributed", None)
    with pytest.raises(ImportError, match=r"falak-ml\[distributed\]"):
        forecast.run_independent(mixed, client=object(), horizon=1, windows=1)
