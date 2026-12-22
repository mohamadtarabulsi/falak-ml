# SPDX-License-Identifier: SUL-1.0
"""Checks that LightGBM sees its Dask workers in one order on every fit."""

# pylint: disable=protected-access

import types

import numpy as np
import pytest

from falak_ml.forecast import _distributed_ranks as ranks


@pytest.fixture(name="client", scope="module")
def _client():
    """Starts three separate worker processes on a private scheduler."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.array")
    with distributed.LocalCluster(
        host="127.0.0.1",
        processes=True,
        n_workers=3,
        threads_per_worker=1,
        dashboard_address="127.0.0.1:0",
        scheduler_kwargs={"dashboard": False},
        memory_limit=0,
    ) as cluster:
        with distributed.Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(3, timeout=30)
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


def test_only_lightgbm_models_are_wrapped(monkeypatch):
    settings = {}
    model = types.SimpleNamespace(
        client="scheduler", set_params=settings.update
    )
    monkeypatch.setattr(ranks, "_homes", lambda client, parts: [])
    assert ranks.ordered(model, []) is model
    assert isinstance(settings["client"], ranks._Ordered)
    monkeypatch.setattr(ranks.xgb, "matches", lambda model: True)
    settings.clear()
    assert ranks.ordered(model, []) is model
    assert not settings
