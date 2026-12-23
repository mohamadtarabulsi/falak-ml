# SPDX-License-Identifier: SUL-1.0
"""Gives LightGBM the same row and worker order each time a model is fitted."""

from collections import abc
import gc
import importlib
import time
import traceback
import types
from typing import Any
import uuid

import numpy as np

from falak_ml.forecast import _distributed_xgboost as xgb

_ATTEMPTS = 3
_RETURN = 60.0  # Seconds in which a stopped worker is usually replaced.
_PATROL = 1.0  # Seconds between two looks at the workers during training.
_PAUSE = 0.003  # Longest delay in seconds until a finished step is noticed.
_LISTEN = 0.02  # Seconds that a worker needs to listen for the others.
_LEADS = 5  # Most of these leads that a worker waits before it connects.
_GRACE = 10.0  # Seconds for the other workers to notice that one is gone.
_running = []  # Fits with a LightGBM step in this process.


def restored(client: Any, count: int) -> dict[str, int]:
    """Gives a stopped worker time to come back and lists who is there."""
    deadline = time.monotonic() + _RETURN
    while len(client.nthreads()) < count and time.monotonic() < deadline:
        time.sleep(0.1)
    workers = client.nthreads()
    if not workers:
        # Dask would wait for one without end.
        raise ConnectionError("No Dask worker is left to train on")
    return workers


def _stored(
    futures: list, rows: list[int], locations: dict, workers: list[str]
) -> dict[str, int]:
    """Counts the rows of neighbouring parts that each worker already holds."""
    held = dict.fromkeys(workers, 0)
    for group, count in zip(futures, rows, strict=True):
        for future in group:
            for worker in locations.get(future.key, ()):
                if worker in held:
                    held[worker] += count
    return held


def _assigned(shares: list[dict[str, int]], free: list[str]) -> list[str]:
    """Gives each share its own worker, where possible one with its rows."""
    homes = [None] * len(shares)
    # Sections whose rows already sit on a free worker choose before the rest.
    for final in (False, True):
        for index, rows in enumerate(shares):
            if homes[index] is None:
                home = max(free, key=rows.__getitem__)
                if final or rows[home]:
                    homes[index] = home
                    free.remove(home)
    return homes


def _homes(client: Any, parts: list) -> list[str]:
    """Assigns consecutive parts to one worker, near their stored rows."""
    distributed = importlib.import_module("distributed")
    futures = [distributed.futures_of(part) for part in parts]
    everything = [future for group in futures for future in group]
    distributed.wait(everything)
    locations = client.who_has(everything)
    free = sorted(client.nthreads())
    sections = np.array_split(np.arange(len(parts)), min(len(parts), len(free)))
    shares = [
        _stored(
            [futures[index] for index in section],
            [len(parts[index]) for index in section],
            locations,
            free,
        )
        for section in sections
    ]
    return [
        home
        for home, section in zip(_assigned(shares, free), sections, strict=True)
        for _ in section
    ]


def _forget(error: Exception) -> None:
    """Deletes the model of a failed step now, in the thread that made it.

    The error keeps the model alive. When Python deletes it later, LightGBM
    closes the connections of the thread, which then belong to the next fit.
    """
    traceback.clear_frames(error.__traceback__)
    gc.collect()


def _connected(
    fit: str, wait: float, function: abc.Callable, *args: Any, **kwargs: Any
) -> Any:
    """Runs a LightGBM step in a thread without connections of its own.

    A fit that lost a peer leaves its sockets behind. The next fit in that
    thread would send to them, even if it needs no other worker.
    """
    booster = importlib.import_module("lightgbm").Booster
    booster.free_network(types.SimpleNamespace())
    _running.append(fit)
    try:
        time.sleep(wait)
        return function(*args, **kwargs)
    except Exception as error:
        _forget(error)
        raise
    finally:
        _running.remove(fit)


def _busy(fit: str) -> bool:
    """Tells if a step of the fit still runs in this worker process."""
    return fit in _running


class _Ordered:
    """Pins training parts and reports their workers in part order.

    LightGBM numbers its workers in the order that the scheduler lists the
    parts. Dask lists them from a set, and it can also move a part to an idle
    worker. Both change how histogram bins are assigned, and so the trees.
    """

    def __init__(self, client: Any, parts: list):
        self._client = client
        self._homes = _homes(client, parts)
        self._name = uuid.uuid4().hex
        self._parts = []
        self._places = {}  # Workers by the key of a step that names them.
        self._started = 0  # Workers that were told to train.

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def _watch(self, jobs: list) -> None:
        """Waits for pinned tasks, which Dask never moves to another worker.

        distributed.wait would report each timeout with an exception that
        keeps the futures of this fit, and so its rows on the workers.
        """
        pause = 0.001
        look = time.monotonic() + _PATROL
        while True:
            states = {job.status for job in jobs}
            if "error" in states or not states & {"pending", "lost"}:
                return
            if time.monotonic() > look:
                if not set(self._homes) <= self._client.nthreads().keys():
                    raise ConnectionError(
                        "A Dask worker stopped during training"
                    )
                look = time.monotonic() + _PATROL
            time.sleep(pause)
            pause = min(2 * pause, _PAUSE)

    def submit(self, function: abc.Callable, *args: Any, **kwargs: Any) -> Any:
        """Starts each step on its worker, without sockets of earlier fits.

        LightGBM opens a socket on every worker and then takes the pair of
        socket and port apart on any of them. A socket cannot move, so those
        steps follow the pair to its worker.
        """
        if "workers" not in kwargs:
            places = (self._places.get(getattr(a, "key", None)) for a in args)
            place = next(filter(None, places), None)
            return self._client.submit(function, *args, workers=place, **kwargs)
        name = getattr(function, "__name__", "step")
        job = self._client.submit(
            _connected,
            self._name,
            self._lead(kwargs),
            function,
            *args,
            key=f"{name}-{uuid.uuid4().hex}",
            **kwargs,
        )
        self._places[job.key] = kwargs["workers"]
        return job

    def _lead(self, options: dict[str, Any]) -> float:
        """Lets the workers with later ranks start to listen first.

        Every worker connects to those after it and tries again only after
        a fifth of a second if one of them doesn't listen yet. LightGBM
        starts the workers in the order of their ranks.
        """
        count = options.get("num_machines")
        if count is None:
            return 0.0
        self._started += 1
        return _LISTEN * min(count - self._started, _LEADS)

    def compute(self, parts: list) -> list:
        """Builds every part on the worker that will train on it."""
        self._parts = [
            self._client.compute(part, workers=[home])
            for part, home in zip(parts, self._homes, strict=True)
        ]
        self._watch(self._parts)
        return self._parts

    def release(self) -> None:
        """Frees the other workers after one of them stopped.

        The parts would keep waiting for their old worker. LightGBM never
        gives up on a peer that stopped before they were connected, so a
        worker that still tries has to start again.
        """
        self._client.cancel(self._parts)
        deadline = time.monotonic() + _GRACE
        while stuck := self._stuck():
            if time.monotonic() > deadline:
                self._client.restart_workers(stuck, raise_for_error=False)
                return
            time.sleep(0.1)

    def _stuck(self) -> list[str]:
        """Lists the workers that still run a step of this fit."""
        found = self._client.run(_busy, self._name, on_error="ignore")
        return [worker for worker, busy in found.items() if busy]

    def gather(self, jobs: Any) -> Any:
        """Collects results unless a worker they depend on has stopped."""
        self._watch(list(jobs.values() if isinstance(jobs, dict) else jobs))
        return self._client.gather(jobs)

    def who_has(self, parts: list) -> dict[str, list[str]]:
        """Lists the training workers by the position of their first part."""
        found = self._client.who_has(parts)
        return {part.key: found[part.key] for part in parts}


def train(
    model: Any, parts: list, data: Any, labels: Any, **options: Any
) -> Any:
    """Fits with a fixed worker order, and again if a worker stops.

    LightGBM cannot finish without a worker that it started on. Dask rebuilds
    the lost rows, and a supervised worker comes back under a new address.
    With as many workers as before the trees are the same. XGBoost needs no
    help with the order.
    """
    client = model.client
    ordered = not xgb.matches(model)
    count = len(client.nthreads())
    for left in reversed(range(_ATTEMPTS)):
        workers = restored(client, count)
        if ordered:
            model.set_params(client=_Ordered(client, parts))
        try:
            return model.fit(data, labels, **options)
        except Exception:  # pylint: disable=broad-exception-caught
            if not left or workers.keys() <= client.nthreads().keys():
                raise
            if ordered:
                model.client.release()
    raise AssertionError("The last attempt returns or raises")
