# SPDX-License-Identifier: SUL-1.0
"""Forecasts with one copy of a pretrained model per device.

Each device gets its own process, which loads the weights once and then waits
for more series. The processes end together with the model that started them.
"""

import math
import weakref

import pandas as pd

from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _device_processes as processes
from falak_ml.forecast import _devices


def shares(names: list[str], parts: int, block: int) -> pd.Series:
    """Assigns sorted series to parts in whole blocks of a batch each.

    Models that read a batch together then see the same neighbors as on one
    device, so the forecasts do not depend on the number of devices.
    """
    names = sorted(names)
    blocks = math.ceil(len(names) / block)
    return pd.Series(
        [index // block * parts // blocks for index in range(len(names))],
        index=names,
    )


class Pool:
    """Keeps one process per device ready for the next forecast."""

    def __init__(self, model, devices: list[str]):
        self._group = processes.Group(
            "falak_ml.forecast._hub_worker",
            devices,
            [()] * len(devices),
            [_devices.alone(name) for name in devices],
        )
        self.close = weakref.finalize(self, self._group.stop)
        for worker in self._group.workers:
            worker.send(model)

    def forecast(
        self,
        history: pd.DataFrame,
        future: pd.DataFrame,
        freq: str,
        block: int,
    ) -> pd.DataFrame:
        """Splits the series over the devices and joins their forecasts.

        Args:
            history: Observed rows of all series.
            future: Requested rows.
            freq: Shared frequency.
            block: Number of series that the model may read together.
        """
        workers = self._group.workers
        names = list(history["unique_id"].unique())
        labels = shares(names, len(workers), block)
        parts = _checkpoint_forecast.split(history, future, labels)
        waiting = {}
        for index, (past, grid, _) in enumerate(parts):
            workers[index].send((past, grid, freq))
            waiting[workers[index]] = index
        results = [None] * len(parts)
        while waiting:
            worker, kind, value = self._group.receive()
            if kind != "done":
                # The others may still work on this request, so start afresh.
                error = self._group.error(worker, value)
                self.close()
                raise error
            results[waiting.pop(worker)] = value
        rows = [positions for *_, positions in parts]
        return _checkpoint_forecast.joined(results, rows, future)
