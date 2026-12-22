# SPDX-License-Identifier: SUL-1.0
"""Measures what a ranking of customers is worth on unseen rows."""

import numpy as np
import pandas as pd

from falak_ml.effects import _estimates


def places(expected: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Ranks rows within each fold, from just above 0 for the best to 1.

    Rows with the same expected effect share the average place.
    """
    ranks = pd.Series(-expected).groupby(folds).rank(method="average")
    return (
        ranks / pd.Series(folds).groupby(folds).transform("size")
    ).to_numpy()


def average(values: np.ndarray, groups) -> _estimates.Estimate:
    """Returns the average with its error."""
    center = values.mean()
    return _estimates.from_influence(
        center, values - center, len(values), groups
    )


def area(pulls: np.ndarray, place: np.ndarray, groups=None):
    """Compares the ranking with treating the same share at random.

    Returns:
        The extra effect per row of the ranked choice, averaged over every
        share from nobody to everybody. This is the area between the uplift
        curve and a straight line, also called the Qini coefficient.
    """
    weight = 1 - place
    return average((weight - weight.mean()) * (pulls - pulls.mean()), groups)


def curve(
    pulls: np.ndarray, place: np.ndarray, level: float, groups=None
) -> pd.DataFrame:
    """Lists the total effect of treating the best tenth, fifth and so on."""
    rows = []
    for share in np.linspace(0.1, 1, 10):
        chosen = place <= share + 1e-9
        total = average(pulls * chosen, groups)
        extra = average(pulls * (chosen - chosen.mean()), groups)
        rows.append(
            {
                "share": round(float(share), 1),
                "effect": total.effect,
                "low": total.bounds(level)[0],
                "high": total.bounds(level)[1],
                "at_random": float(chosen.mean() * pulls.mean()),
                "extra": extra.effect,
                "extra_low": extra.bounds(level)[0],
                "extra_high": extra.bounds(level)[1],
            }
        )
    return pd.DataFrame(rows)


def policies(
    pulls: np.ndarray,
    expected: np.ndarray,
    cost: float,
    level: float,
    groups=None,
) -> pd.DataFrame:
    """Compares whom to treat by the effect per row after costs."""
    chosen = expected > cost
    share = float(chosen.mean())
    worth = pulls - cost
    found = {
        "nobody": (0.0, np.zeros(len(worth))),
        "everyone": (1.0, worth),
        "random": (share, worth * share),
        "chosen": (share, worth * chosen),
    }
    rows = []
    for name, (part, values) in found.items():
        guess = average(values, groups)
        rows.append((name, part, guess.effect, *guess.bounds(level)))
    return pd.DataFrame(
        rows, columns=["treat", "share", "value", "low", "high"]
    )
