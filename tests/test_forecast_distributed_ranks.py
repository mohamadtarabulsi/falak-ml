# SPDX-License-Identifier: SUL-1.0
"""Checks the order of LightGBM's Dask workers and fits that lose one."""

# pylint: disable=protected-access

import contextlib
import gc
import operator
import os
import signal
import subprocess
import sys
import threading
import time
import types
import weakref

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _distributed_ranks as ranks
from falak_ml.forecast.distributed_frame import fit_distributed_frame
from falak_ml.forecast.pooled import distributed_model


@contextlib.contextmanager
def _cluster(workers):
    """Starts separate worker processes on a private scheduler."""
    distributed = pytest.importorskip("distributed")
    dask = pytest.importorskip("dask")
    pytest.importorskip("dask.array")
    # A busy machine can need longer than usual to start a worker again.
    patient = {"distributed.deploy.lost-worker-timeout": "600s"}
    with (
        dask.config.set(patient),
        distributed.LocalCluster(
            host="127.0.0.1",
            processes=True,
            n_workers=workers,
            threads_per_worker=1,
            dashboard_address="127.0.0.1:0",
            scheduler_kwargs={"dashboard": False},
            memory_limit=0,
        ) as cluster,
    ):
        with distributed.Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(workers, timeout=30)
            yield client


@pytest.fixture(name="client", scope="module")
def _client():
    with _cluster(3) as client:
        yield client


def _parts(client, homes):
    """Stores each two-row part on the given worker."""
    arrays = pytest.importorskip("dask.array")
    return [
        arrays.from_delayed(
            client.submit(
                np.full, (2, 1), index, dtype=float, workers=[home], pure=False
            ),
            shape=(2, 1),
            dtype=float,
        )
        for index, home in enumerate(homes)
    ]


def _placed(client, parts):
    """Computes the parts as LightGBM does and lists their workers."""
    delayed = pytest.importorskip("dask").delayed
    ordered = ranks._Ordered(client, parts)
    jobs = ordered.compute([delayed(part.to_delayed()[0, 0]) for part in parts])
    assert [job.result()[0, 0] for job in jobs] == list(range(len(parts)))
    found = ordered.who_has(jobs)
    assert list(found) == [job.key for job in jobs]
    return [workers[0] for workers in found.values()]


def test_parts_stay_where_their_rows_are(client):
    first, second, third = sorted(client.nthreads())
    with client.as_current():
        homes = [third, first, second]
        assert _placed(client, _parts(client, homes)) == homes


def test_parts_sharing_a_worker_spread_out(client):
    first, second, third = sorted(client.nthreads())
    with client.as_current():
        parts = _parts(client, [third, third, first])
        assert _placed(client, parts) == [third, second, first]
        # Neighbors train together when there are more parts than workers.
        parts = _parts(client, [second, first, first, third])
        assert _placed(client, parts) == [first, first, second, third]


def _open():
    """Stands in for the socket and the port that LightGBM opens."""
    return threading.Lock(), os.getpid()


def test_sockets_stay_on_their_worker(client):
    """Dask must not try to send an open socket to an idle worker."""
    home = max(client.nthreads())
    with client.as_current():
        ordered = ranks._Ordered(client, _parts(client, [home]))
    pair = ordered.submit(_open, workers=[home], pure=False)
    steps = [ordered.submit(operator.itemgetter(i), pair) for i in (0, 1)]
    assert steps[1].result() != os.getpid()
    tasks = client.cluster.scheduler.tasks
    for job in (pair, *steps):
        assert tasks[job.key].worker_restrictions == {home}
    # Dask learns how long each kind of step takes from its name.
    assert pair.key.startswith("_open-")


@pytest.mark.parametrize("count", [1, 3, 9])
def test_workers_with_later_ranks_start_first(count):
    """Nobody connects before the others listen, and no wait gets long."""
    ordered = ranks._Ordered.__new__(ranks._Ordered)
    ordered._started = 0
    waits = [ordered._lead({"num_machines": count}) for _ in range(count)]
    assert waits == sorted(waits, reverse=True) and waits[-1] == 0
    assert len(set(waits)) == min(count, ranks._LEADS + 1)
    assert waits[0] <= 0.1
    assert ordered._lead({"workers": ["a"]}) == 0


def test_workers_load_only_what_folds_need():
    """Every new worker waits for these imports before the first trial."""
    code = (
        "import sys, falak_ml.forecast._distributed_folds; "
        "names = ('catalog', 'neural', 'four_theta'); "
        "found = [n for n in names if f'falak_ml.forecast.{n}' in sys.modules];"
        "assert not found, found"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _stopping(marker, *, early=False):
    """Kills one worker, once, before it connects or after its first tree."""
    submit = ranks._Ordered.submit

    def start(ordered, function, *args, **kwargs):
        def stop(_):
            with contextlib.suppress(FileExistsError):
                marker.touch(exist_ok=False)
                os.kill(os.getpid(), signal.SIGKILL)

        def stopped(*args, **kwargs):
            if early:
                stop(None)
            return function(*args, callbacks=[stop], **kwargs)

        training = getattr(function, "__name__", "") == "_train_part"
        step = stopped if training else function
        return submit(ordered, step, *args, **kwargs)

    return start


def _fit(client, **options):
    """Trains five small trees on a table that Dask can rebuild."""
    dd = pytest.importorskip("dask.dataframe")
    lightgbm = pytest.importorskip("lightgbm.dask")
    dates = pd.date_range("2025-01-01", periods=60)
    table = pd.DataFrame(
        {
            "unique_id": np.repeat(list("abcd"), len(dates)),
            "ds": np.tile(dates, 4),
            "y": np.random.default_rng(5).normal(size=240).cumsum(),
        }
    )
    recipe = distributed_model(
        client,
        lags=[1, 2],
        windows=[3],
        ewm=[],
        calendar=False,
        estimator=lightgbm.DaskLGBMRegressor(
            n_estimators=5, min_child_samples=5, verbosity=-1
        ),
        **options,
    )
    return fit_distributed_frame(dd.from_pandas(table, npartitions=3), recipe)


def test_a_finished_fit_leaves_nothing_behind(client, monkeypatch):
    """Rows and sockets leave the workers without the garbage collector."""
    monkeypatch.setattr(ranks, "_PATROL", 0.01)
    tasks = client.cluster.scheduler.tasks
    steps = ("_acquire_port-", "_train_part-")
    threshold = gc.get_threshold()
    gc.set_threshold(0)  # Dask calls gc.enable, which would undo gc.disable.
    try:
        assert _fit(client).n_trees == 5
        deadline = time.monotonic() + 30
        while left := [t for t in list(tasks) if str(t).startswith(steps)]:
            assert time.monotonic() < deadline, left
            time.sleep(0.05)
    finally:
        gc.set_threshold(*threshold)


@pytest.mark.parametrize(
    "workers, mix_rows, early",
    [
        (1, False, False),
        (2, False, False),
        (2, True, False),
        (2, False, True),
    ],
)
def test_a_stopped_worker_does_not_change_the_trees(
    workers, mix_rows, early, monkeypatch, tmp_path
):
    """Trains again on the replacement instead of failing or waiting."""
    marker = tmp_path / "stopped"
    monkeypatch.setattr(ranks, "_RETURN", 600.0)  # For a busy machine.
    with _cluster(workers) as client:
        expected = _fit(client, mix_rows=mix_rows).predict(7)
        before = set(client.nthreads())
        stopping = _stopping(marker, early=early)
        monkeypatch.setattr(ranks._Ordered, "submit", stopping)
        actual = _fit(client, mix_rows=mix_rows).predict(7)
        assert marker.exists()
        # The other worker cannot leave a connection that never opens.
        assert len(before - set(client.nthreads())) == 1 + early
        pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("workers", [2, 1])
def test_a_worker_without_replacement(workers, monkeypatch, tmp_path):
    """The survivor drops its connection to the worker that stopped."""
    distributed = pytest.importorskip("distributed")
    marker = tmp_path / "stopped"
    monkeypatch.setattr(ranks, "_RETURN", 0.0)

    async def stay_down(nanny):
        return nanny.status

    with _cluster(workers) as client:
        monkeypatch.setattr(distributed.Nanny, "instantiate", stay_down)
        monkeypatch.setattr(ranks._Ordered, "submit", _stopping(marker))
        if workers == 1:
            with pytest.raises(ConnectionError, match="No Dask worker is left"):
                _fit(client)
        else:
            assert _fit(client).n_trees == 5
        assert marker.exists()
        assert len(client.nthreads()) == workers - 1


def test_a_failed_step_leaves_no_model_behind():
    """Deleting it later would close the connections of the next fit."""
    pytest.importorskip("lightgbm")
    models = []

    def fail():
        model = threading.Event()  # Any object that can hold itself.
        model.itself = model
        models.append(weakref.ref(model))
        raise ValueError("The other worker is gone")

    with pytest.raises(ValueError, match="is gone") as caught:
        ranks._connected("fit", 0.0, fail)
    assert caught.tb and models[0]() is None


def _model(fit, addresses):
    """Fakes an estimator whose scheduler lists the given workers in turn."""
    listed = iter(addresses)
    settings = {}
    client = types.SimpleNamespace(nthreads=lambda: {next(listed): 1})
    model = types.SimpleNamespace(
        client=client, set_params=settings.update, fit=fit
    )
    return model, settings


def test_only_lightgbm_models_are_wrapped(monkeypatch):
    monkeypatch.setattr(ranks, "_homes", lambda client, parts: [])

    def fit(data, labels, **options):
        return data, labels, options

    model, settings = _model(fit, "aaa")
    expected = ("rows", "y", {"sample_weight": 2})
    assert ranks.train(model, [], "rows", "y", sample_weight=2) == expected
    assert isinstance(settings["client"], ranks._Ordered)
    monkeypatch.setattr(ranks.xgb, "matches", lambda model: True)
    model, settings = _model(fit, "aaa")
    assert ranks.train(model, [], "rows", "y", sample_weight=2) == expected
    assert not settings


@pytest.mark.parametrize("addresses, attempts", [("aaaa", 1), ("abcdefghi", 3)])
def test_errors_with_all_workers_present_are_final(
    addresses, attempts, monkeypatch
):
    """Repeats a fit only for lost workers, and not without end."""
    monkeypatch.setattr(ranks.xgb, "matches", lambda model: True)
    # The first look counts the workers. Each attempt then looks three times.
    pairs = zip(addresses, addresses[1:])
    addresses = "a" + "".join(old + old + new for old, new in pairs)
    calls = []

    def fit(data, labels):
        calls.append((data, labels))
        raise ValueError("Wrong settings")

    model, _ = _model(fit, addresses)
    with pytest.raises(ValueError, match="Wrong settings"):
        ranks.train(model, [], "rows", "y")
    assert len(calls) == attempts
