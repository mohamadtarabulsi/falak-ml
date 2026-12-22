# SPDX-License-Identifier: SUL-1.0
"""Finds weights that are never negative and add up to one."""

import numpy as np
from scipy import optimize


def weights(
    parts: np.ndarray, target: np.ndarray, penalty: float = 0.0
) -> np.ndarray:
    """Mixes columns so that they come closest to the target.

    Minimizes |parts w - target|^2 + penalty |w|^2 with w at or above zero
    and a sum of one. Under that sum the objective equals |C w|^2 for some
    matrix C, so scaling the answer of min |C u|^2 + (sum(u) - 1)^2 over
    nonnegative u solves it exactly.

    Args:
        parts: One column per thing to mix.
        target: Values to come close to.
        penalty: Cost of putting much weight on few columns.
    """
    count = parts.shape[1]
    gaps = parts - target[:, None]
    scale = np.sqrt(np.mean(gaps**2)) or 1.0
    rows = [gaps / scale / np.sqrt(len(gaps))]
    if penalty > 0:
        rows.append(np.eye(count) * np.sqrt(penalty / len(gaps)) / scale)
    rows.append(np.ones((1, count)))
    wanted = np.zeros(sum(map(len, rows)))
    wanted[-1] = 1.0
    found = optimize.nnls(np.vstack(rows), wanted, maxiter=50 * count + 100)[0]
    return found / found.sum()
