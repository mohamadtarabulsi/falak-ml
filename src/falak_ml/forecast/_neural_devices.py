# SPDX-License-Identifier: SUL-1.0
"""Trains one network on several devices of this computer.

Each device gets its own process with a copy of the network. The processes
read the training data from one memory-mapped file, so the panel is not
copied for each of them. This process starts them, runs the callbacks and
stops all of them as soon as one fails.
"""

from __future__ import annotations

import functools
import pathlib
import pickle
import tempfile

import cloudpickle
import torch

from falak_ml.forecast import _device_processes as processes
from falak_ml.forecast import _devices
from falak_ml.forecast import _neural_collective
from falak_ml.forecast import neural_training

_ALIGNMENT = 64


def _pack(job, folder: pathlib.Path) -> None:
    """Writes arrays apart from the rest, for reading without a copy."""
    buffers = []
    payload = cloudpickle.dumps(job, protocol=5, buffer_callback=buffers.append)
    spans = []
    with open(folder / "arrays.bin", "wb") as stream:
        for buffer in buffers:
            view = buffer.raw()
            stream.write(bytes(-stream.tell() % _ALIGNMENT))
            spans.append((stream.tell(), view.nbytes))
            stream.write(view)
        stream.write(b"\0")
    with open(folder / "job.pkl", "wb") as stream:
        pickle.dump((payload, spans), stream)


def _supervise(group: processes.Group, callbacks):
    """Answers epoch events until every process has finished."""
    waiting = set(group.workers)
    result = None
    while waiting:
        worker, kind, value = group.receive()
        if kind == "epoch":
            worker.send(neural_training.notify(callbacks, value))
        elif kind == "done":
            waiting.remove(worker)
            result = value or result
        elif worker in waiting:
            raise group.error(worker, value)
    return cloudpickle.loads(result)


def _launch(devices, recipe, args, kwargs):
    """Runs the same training call on every device and returns one result."""
    callbacks = neural_training.listeners(kwargs.get("callbacks", ()))
    # A process checks targets itself when it continues a stopped fit.
    targets = neural_training.targets(callbacks)
    kwargs = kwargs | {"callbacks": (bool(callbacks), targets)}
    with tempfile.TemporaryDirectory(prefix="falak-train-") as folder:
        try:
            _pack((recipe, args, kwargs), pathlib.Path(folder))
        except (TypeError, AttributeError, pickle.PicklingError) as error:
            raise TypeError(
                "devices needs data and settings that can be copied to other "
                f"processes: {error}. Use devices=1 for this fit."
            ) from error
        group = processes.Group(
            "falak_ml.forecast._neural_worker",
            devices,
            [
                (folder, str(rank), str(len(devices)), name)
                for rank, name in enumerate(devices)
            ],
        )
        try:
            return _supervise(group, callbacks)
        finally:
            group.stop()


def spread(train):
    """Lets a training function use every device that its recipe names."""

    @functools.wraps(train)
    def run(recipe, *args, **kwargs):
        devices = ()
        if (
            recipe.devices != 1
            and kwargs.get("probe") is None
            and _neural_collective.active() is None
        ):
            devices = _devices.names(
                recipe.device, recipe.devices, torch.cuda.device_count()
            )
        if len(devices) < 2:
            return train(recipe, *args, **kwargs)
        return _launch(devices, recipe, args, kwargs)

    return run
