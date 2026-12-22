# SPDX-License-Identifier: SUL-1.0
"""One training process of _neural_devices, started once per device."""

from __future__ import annotations

import datetime
import mmap
import pathlib
import pickle
import sys

import cloudpickle
import torch
from torch import distributed as dist

from falak_ml.forecast import _device_line
from falak_ml.forecast import _neural_backend
from falak_ml.forecast import _neural_collective
from falak_ml.forecast import _neural_replica

# The first process waits for callbacks, which may take a while. A process
# that fails ends the others at once, whatever this limit is.
_PATIENCE = datetime.timedelta(hours=1)


def _unpack(folder: pathlib.Path):
    """Maps the arrays, which stay shared until a process changes them."""
    with open(folder / "job.pkl", "rb") as stream:
        payload, spans = pickle.load(stream)
    with open(folder / "arrays.bin", "rb") as stream:
        memory = memoryview(
            mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
        )
    buffers = [memory[start : start + size] for start, size in spans]
    return pickle.loads(payload, buffers=buffers)


def _train(line, folder: pathlib.Path, rank: int, size: int, name: str):
    """Joins the group, trains and returns the result of the first process."""
    cuda = name.startswith("cuda")
    if cuda:
        torch.cuda.set_device(name)
    recipe, args, kwargs = _unpack(folder)
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        init_method=(folder / "group").as_uri(),
        rank=rank,
        world_size=size,
        timeout=_PATIENCE,
    )

    def observe(event) -> bool:
        """Shows an epoch to the caller's callbacks, False to stop."""
        line.send("epoch", event)
        return not line.receive()

    watched, targets = kwargs["callbacks"]
    kwargs["callbacks"] = ((observe,) if watched else ()) + targets
    with _neural_collective.joined(_neural_replica.Replica()):
        result = _neural_backend.train(recipe, *args, **kwargs)
    return None if rank else cloudpickle.dumps(result)


def main() -> None:
    """Trains on one device and reports the result or the reason."""
    folder, rank, size, name = sys.argv[1:]
    line = _device_line.Line()
    try:
        result = _train(line, pathlib.Path(folder), int(rank), int(size), name)
    except Exception as error:  # pylint: disable=broad-exception-caught
        line.fail(error)
        _device_line.leave(1)
    line.send("done", result)
    _device_line.leave(0)


if __name__ == "__main__":
    main()
