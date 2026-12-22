# SPDX-License-Identifier: SUL-1.0
"""Builds dated inputs and predictions for monitoring tests."""

import datetime

import numpy as np

from falak_ml import dataset
from falak_ml import training

DAY = datetime.timedelta(days=1)
START = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC)


def batch(
    start: int = 0,
    values: tuple[float, ...] = (1, 2, 2, 3),
    targets: tuple[float, ...] | None = None,
) -> dataset.Dataset:
    """Returns daily observations with a one-day label horizon."""
    times = tuple(
        START + DAY * day for day in range(start, start + len(values))
    )
    return dataset.Dataset(
        decision_times=times,
        available_at=tuple(time - DAY for time in times),
        label_ends=() if targets is None else tuple(t + DAY for t in times),
        features=("signal",),
        target=None if targets is None else "target",
        x=np.array(values, dtype=float).reshape(-1, 1),
        y=None if targets is None else np.array(targets, dtype=float),
    )


def evaluation(data: dataset.Dataset) -> training.Evaluation:
    """Returns a known set of predictions for the last two rows."""
    # Last two predictions miss by 0.25 each.
    rows = tuple(
        training.Prediction(0, index, data.decision_times[index], actual, pred)
        for index, actual, pred in [(2, 0, 0.25), (3, 1, 0.75)]
    )
    return training.Evaluation(rows, 1, "Brier score", 0.0625)
