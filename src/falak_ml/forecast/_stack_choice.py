# SPDX-License-Identifier: SUL-1.0
"""Uses learned corrections only as far as they helped at earlier dates.

For each origin:
    plain = the mean or the one candidate with the lowest error so far
    share = 0
    if a trained stack made forecasts for targets that are out by now:
        errors = error of plain + share * (stack - plain) for shares 0 to 1
        share = the largest one with an error close to the lowest, which is
                within one standard error over the series
    forecast = plain + share * (stack - plain)
"""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _blends_grid
from falak_ml.forecast import automatic

MEAN = "mean"
_SHARES = np.linspace(0, 1, 11)


def center(points: np.ndarray) -> np.ndarray:
    """Averages the candidates of each row."""
    return automatic.weighted_average(points, np.ones(points.shape[1]))


@dataclasses.dataclass(frozen=True)
class Mix:
    """How the forecasts of one origin come about.

    Attributes:
        plain: "mean" or the name of a candidate.
        share: Part of the way from the plain forecast to the stacked one.
    """

    plain: str = MEAN
    share: float = 1.0

    def forecast(
        self, panel: _blends_grid.Panel, stacked: np.ndarray
    ) -> np.ndarray:
        """Moves the plain forecast of each row towards the stacked one."""
        if self.share == 1:
            return stacked
        plain = _plain(panel, self.plain)
        return plain + self.share * (stacked - plain)


def _plain(panel: _blends_grid.Panel, name: str) -> np.ndarray:
    if name == MEAN:
        return center(panel.points)
    return panel.points[:, panel.names.index(name)]


def _losses(ids: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """Sums absolute errors by series, next to the lowest of each one."""
    codes, names = pd.factorize(ids)
    total = np.zeros((len(names), errors.shape[1]))
    np.add.at(total, codes, np.abs(errors))
    size = total.min(axis=1, keepdims=True)
    size = np.where(size > 0, size, total.mean(axis=1, keepdims=True))
    return total / np.where(size > 0, size, 1)


def _close(losses: np.ndarray) -> np.ndarray:
    """Marks the columns within one standard error of the lowest mean."""
    more = losses - losses[:, [losses.mean(axis=0).argmin()]]
    error = more.std(axis=0) / np.sqrt(max(len(more) - 1, 1))
    return more.mean(axis=0) <= error


@dataclasses.dataclass(frozen=True)
class Record:
    """Forecasts of all origins, from which each one learns the past.

    Attributes:
        panel: Forecasts of the candidates.
        stacked: Forecasts of the trained stack, or the mean at cold start.
        learned: Marks the rows that a trained stack forecast.
        minimum: Released rows that are needed for a decision.
    """

    panel: _blends_grid.Panel
    stacked: np.ndarray
    learned: np.ndarray
    minimum: int

    def _score(self, known: np.ndarray, options: np.ndarray) -> np.ndarray:
        """Returns the losses of each option by series on released rows."""
        rows = self.panel.rows
        actual = rows["actual"].to_numpy()[known]
        ids = rows["unique_id"].to_numpy()[known]
        return _losses(ids, options - actual[:, None])

    def mix(self, date: np.datetime64) -> Mix:
        """Decides from the targets that were released before a date."""
        panel = self.panel
        released = panel.rows["available_at"].to_numpy() < date
        if released.sum() < self.minimum:
            return Mix(share=0.0)
        names = (MEAN, *panel.names)
        options = np.column_stack([_plain(panel, name) for name in names])
        losses = self._score(released, options[released])
        plain = int(losses.mean(axis=0).argmin())
        tested = released & self.learned
        if tested.sum() < self.minimum:
            return Mix(names[plain], 0.0)
        start = options[tested, plain][:, None]
        steps = start + _SHARES * (self.stacked[tested][:, None] - start)
        good = _SHARES[_close(self._score(tested, steps))]
        return Mix(names[plain], float(good.max()))


def apply(record: Record) -> tuple[np.ndarray, dict]:
    """Returns the forecasts of all origins and the mix of each one."""
    origins = record.panel.rows["origin"].to_numpy()
    result, mixes = record.stacked.copy(), {}
    for date in np.unique(origins):
        mix = mixes[pd.Timestamp(date)] = record.mix(date)
        rows = origins == date
        result[rows] = mix.forecast(record.panel, record.stacked)[rows]
    return result, mixes
