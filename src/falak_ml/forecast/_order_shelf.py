# SPDX-License-Identifier: SUL-1.0
"""Simulate a shelf that is refilled by some ordering rule."""

import numpy as np

from falak_ml.forecast import _order_math as order_math


class Shelf:
    """Stock and open orders of all items, sold oldest first.

    Attributes:
        coming: Units per item that arrive at the start of each period.
        missing: Units per item and period that customers did not get.
        left: Units per item on hand at the end of each period.
        expired: Units per item that could no longer be sold after a period.
    """

    def __init__(self, stock: np.ndarray, length: int, life: np.ndarray):
        """Starts with fresh stock and nothing on its way.

        Args:
            stock: Units on hand per item.
            length: Periods to simulate.
            life: Periods that a unit can be sold, or infinity.
        """
        limited = np.isfinite(life)
        self.aging = bool(limited.any())
        slots = int(life[limited].max()) + 1 if self.aging else 1
        # Units in the last slot never get older.
        self._slot = np.where(limited, life - 1, slots - 1).astype(int)
        self._units = np.zeros((len(stock), slots))
        self.coming = np.zeros((len(stock), length))
        shape = (3, len(stock), length)
        self.missing, self.left, self.expired = np.zeros(shape)
        self._add(stock)

    def _add(self, units: np.ndarray) -> None:
        self._units[np.arange(len(units)), self._slot] += units

    @property
    def total(self) -> np.ndarray:
        """Returns the units on hand."""
        return self._units.sum(axis=1)

    def order(self, units: np.ndarray, arrival: np.ndarray) -> None:
        """Adds orders that arrive at the start of the given periods."""
        np.add.at(self.coming, (np.arange(len(units)), arrival), units)

    def play(self, step: int, demand: np.ndarray) -> None:
        """Receives and sells for one period, then removes expired units."""
        self._add(self.coming[:, step])
        sold = np.minimum(demand, self.total)
        oldest = np.cumsum(self._units, axis=1) - sold[:, None]
        self._units = np.clip(oldest, 0, self._units)
        if self.aging:
            self.expired[:, step] = self._units[:, 0]
            self._units[:, :-2] = self._units[:, 1:-1]
            self._units[:, -2] = 0
        self.missing[:, step] = demand - sold
        self.left[:, step] = self.total


def fill_up(
    target: np.ndarray, shelf: Shelf, step: int, limits: order_math.Limits
) -> np.ndarray:
    """Orders what is missing to a fixed stock, the usual simple rule.

    Args:
        target: Units to have on hand and on order.
        shelf: Current stock and open orders.
        step: Number of the current period.
        limits: Packs, smallest orders and common limits.

    Returns:
        Units to order per item.
    """
    position = shelf.total + shelf.coming[:, step:].sum(axis=1)
    wanted = np.maximum(target - position, 0)
    smallest = np.maximum(limits.least, limits.pack)
    units = np.where(wanted > 0, np.maximum(wanted, smallest), 0)
    units = order_math.packs(units, limits.pack)
    if limits.fits(units):
        return units
    share = 1 / max(units @ limits.weight, 1.0)
    return order_math.packs(units * share, limits.pack, up=False)
