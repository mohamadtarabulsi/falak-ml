# SPDX-License-Identifier: SUL-1.0
"""Prepares the released history of a panel for a pretrained network."""

import dataclasses

import numpy as np
from numpy import typing as npt
import pandas as pd

from falak_ml.forecast import _pretrained_units
from falak_ml.forecast import _regression_features

Array = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class Reads:
    """Describes what a network accepts besides complete target histories.

    Attributes:
        starts: Whether one call takes series with different first dates, as
            NaN before each start.
        least: Smallest standard deviation of a target that it reads as it is.
    """

    starts: bool = False
    least: float = 1e-3


@dataclasses.dataclass(frozen=True)
class Inputs(_regression_features.Panel):
    """Remembers the units of the targets.

    Attributes:
        center: Value subtracted from each series.
        scale: Divisor of each series after that.
    """

    center: Array
    scale: Array

    def restore(self, values: Array) -> Array:
        """Returns forecasts by series, lead and level in the data's units."""
        return values * self.scale[..., None] + self.center[..., None]


def read(
    history: pd.DataFrame, future: pd.DataFrame, freq: str, reads: Reads
) -> Inputs:
    """Checks release times and builds the matrices of all series.

    Returns:
        Targets and known inputs in units that 32 bits can represent.
        Series that start later have NaN before their first date.
    """
    panel = _regression_features.padded_panel(
        history, future, freq, use_known=True
    )
    targets, center, scale = _pretrained_units.readable(
        panel.targets, reads.least
    )
    # The units of known inputs don't return in a forecast.
    known, _, _ = _pretrained_units.readable(np.moveaxis(panel.known, -1, 1))
    return Inputs(
        targets,
        np.moveaxis(known, 1, -1),
        panel.keys,
        panel.horizon,
        releases=panel.releases,
        known_at=panel.known_at,
        center=center,
        scale=scale,
    )
