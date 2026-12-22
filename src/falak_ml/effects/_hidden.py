# SPDX-License-Identifier: SUL-1.0
"""Measures how strong an unseen cause must be to overturn an effect.

The strength of a hidden cause is the share it explains of what the inputs
leave open, both in the treatment and in the outcome. The formulas follow
Cinelli and Hazlett (2020), "Making Sense of Sensitivity".
"""

import numpy as np
import pandas as pd

from falak_ml.effects import _learners
from falak_ml.effects import _nuisances
from falak_ml.tables import _encoding


def needed(effect: float, exposure: float) -> float:
    """Returns the strength that brings an effect to zero.

    Args:
        effect: Effect to explain away.
        exposure: Shift caused by a hidden cause of full strength.

    Returns:
        A share from zero to one that the hidden cause would have to explain
        in the treatment and in the outcome alike.
    """
    if exposure == 0:
        return 1.0
    square = (effect / exposure) ** 2
    return float((np.sqrt(square**2 + 4 * square) - square) / 2)


def shift(treatment: float, outcome: float, exposure: float) -> float:
    """Returns how far a hidden cause of the given strengths moves effects."""
    treatment = min(treatment, 1 - 1e-9)
    return float(exposure * np.sqrt(outcome * treatment / (1 - treatment)))


def _design(rows: _nuisances.Rows) -> tuple[np.ndarray, list[str]]:
    """Codes inputs as smooth curves and notes where each part came from."""
    parts, names = [], []
    for column in rows.columns:
        if column.role == "ignored":
            continue
        encoder = _encoding.Encoder((column,)).fit(rows.frame)
        inputs = encoder.transform(rows.frame)
        block = np.asarray(_learners.curves().fit_transform(inputs), float)
        block = block - block.mean(axis=0)
        spread = block.std(axis=0)
        varied = spread > 1e-9
        parts.append(block[:, varied] / spread[varied])
        names += [column.name] * int(varied.sum())
    return np.hstack(parts), names


def _explained(
    design: np.ndarray, answer: np.ndarray, blocks: list[np.ndarray]
) -> list[float]:
    """Returns the share each block explains of what the others leave open."""
    # The small ridge keeps categories, which add up to one, solvable.
    gram = design.T @ design + 1e-6 * len(design) * np.eye(design.shape[1])
    inverse = np.linalg.inv(gram)
    slopes = inverse @ design.T @ answer
    left = float(np.sum((answer - design @ slopes) ** 2))
    shares = []
    for block in blocks:
        part = slopes[block]
        lost = part @ np.linalg.solve(inverse[np.ix_(block, block)], part)
        shares.append(float(lost / (lost + left)) if lost + left > 0 else 0.0)
    return shares


def compare(rows: _nuisances.Rows, exposure: float) -> pd.DataFrame:
    """Shows what a hidden cause as strong as each input would do."""
    names = ["input", "treatment_share", "outcome_share", "shift"]
    if all(column.role == "ignored" for column in rows.columns):
        return pd.DataFrame(columns=names)
    design, owners = _design(rows)
    inputs = list(dict.fromkeys(owners))
    blocks = [np.flatnonzero(np.array(owners) == name) for name in inputs]
    treatment = rows.treatment - rows.treatment.mean()
    outcome = rows.outcome - rows.outcome.mean()
    first = _explained(design, treatment, blocks)
    both = np.column_stack([design, treatment / treatment.std()])
    second = _explained(both, outcome, blocks)
    table = pd.DataFrame(
        {
            "input": inputs,
            "treatment_share": first,
            "outcome_share": second,
            "shift": [
                shift(one, two, exposure) for one, two in zip(first, second)
            ],
        }
    )
    return table.sort_values("shift", ascending=False, ignore_index=True)
