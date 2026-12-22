# SPDX-License-Identifier: SUL-1.0
"""Selects the part of each history that the Toto networks read well."""

import dataclasses

import numpy as np
from numpy import typing as npt

Array = npt.NDArray[np.float64]
Steps = npt.NDArray[np.int64]

# The longest history in training. On longer ones the errors of both networks
# grow, and those of Toto 2 grow quickly.
_LONGEST = 4096


@dataclasses.dataclass(frozen=True)
class Window:
    """Holds equally long inputs with time on the last axis.

    Attributes:
        values: Finite numbers, also where the network doesn't read them.
        seen: Whether the network reads each value.
    """

    values: Array
    seen: npt.NDArray[np.bool_]


def starts(first: Steps, width: int, patch: int) -> Steps:
    """Returns the step at which a network starts to read each series.

    Args:
        first: Step of the first value of each series.
        width: Number of steps in the panel.
        patch: Number of steps that the network reads at once.
    """
    return np.maximum(first, width - _LONGEST // patch * patch)


def window(values: Array, first: Steps, begin: int) -> Window:
    """Takes the steps from begin, which can lie before the history.

    Args:
        values: Numbers with series on the first and time on the last axis.
        first: Step at which each series starts. Steps before it repeat its
            first value, because Toto 2 always reads the whole latest patch.
        begin: First step to take.
    """
    steps = np.arange(begin, values.shape[-1])
    first = first.reshape(-1, *[1] * (values.ndim - 1))
    places = np.maximum(steps, first)
    seen = np.broadcast_to(steps >= first, (*values.shape[:-1], len(steps)))
    return Window(np.take_along_axis(values, places, axis=-1), seen)
