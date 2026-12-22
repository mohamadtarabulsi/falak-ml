# SPDX-License-Identifier: SUL-1.0
"""Suggests how to divide a budget between channels."""

import numpy as np

from falak_ml.effects import _spend_fit

_STEPS = 400


def divide(
    fit: _spend_fit.Fit, now: np.ndarray, budget: float, limit: float
) -> np.ndarray:
    """Gives each slice of the budget to the channel that gains most from it.

    Saturating curves make every further slice worth less, so this greedy
    choice finds the best split for the average of all explanations.

    Args:
        fit: Explanations of the sales.
        now: Current spend per period and channel.
        budget: Spend per period to divide.
        limit: Largest change of a channel, as a share of its spend now.
    """
    scale = budget / now.sum()
    low, high = now * scale * (1 - limit), now * scale * (1 + limit)
    spend = low.copy()
    slice_size = (budget - low.sum()) / _STEPS
    for _ in range(_STEPS):
        more = np.minimum(spend + slice_size, high)
        gain = (fit.adds(more) - fit.adds(spend)).mean(axis=0)
        gain[spend + slice_size > high + 1e-9 * budget] = -np.inf
        spend[int(np.argmax(gain))] += slice_size
    return spend
